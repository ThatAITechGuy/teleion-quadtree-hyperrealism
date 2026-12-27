/**
 * Teleion Iterative High-Poly Aerospace Polygon Escalator (Pass 1 -> Pass 5)
 * ===========================================================================
 * Iteratively upgrades any 1:1 SI metric aircraft from buildAircraft() across
 * 5 progressive cinema detail passes (4.6K-21K -> 150,000-340,000+ triangles),
 * adding curvature-preserving Phong/Hermite triangle subdivision (box-clamped
 * for <= 0.1% geometric drift), crystal-clear iridescent canopies with full
 * 3D sculpted cockpits/pilots/HUDs/MFDs, multi-petal variable-area titanium
 * exhaust nozzles, spinning 24-blade intake compressor fans, hard-surface
 * aerodynamic hardware, 3D AIM-9X/AIM-120 ordnance, aviation navigation/strobe
 * /EL slime lights, 3,500-5,500 surface-anchored 3D instanced metallic rivets,
 * and 2048x2048 5-channel PBR + 16x micro-detail normal stacking with GPU
 * dFdx/dFdy Toksvig/LEADR anti-firefly shading.
 *
 * Strictly preserves 1:1 USAF/NASA/USN Box3 dimensions and all live kinematic
 * animations (F-14D variable wing sweep, F-22A 2D thrust vectoring, SR-71A
 * Mach-3 translating inlet shock spikes).
 *
 * Zero external CDNs, zero flatShading, zero wireframe, >= 16 radial segments.
 */

import * as THREE from '../vendor/three.module.js';
import {
  AIRCRAFT_FINISH_SPECS,
  createAerospacePBR2KSet,
  injectUltraDetailAndLEADR
} from './aerospace_pbr_2k_textures.js';

export const DETAIL_PASS_SPECS = {
  1: {
    pass: 1,
    code: 'PASS_1_BLOCKOUT',
    name: 'Blockout Baseline',
    summary: 'Unmodified 1:1 SI metric baseline airframe for side-by-side comparison.',
    targetTriangles: '4,500 - 21,000',
    textureResolution: 1024,
    pbrChannels: 3,
    subdivIterations: 0,
    features: ['1:1 USAF/NASA Box3 baseline', '3-channel 1024px PBR']
  },
  2: {
    pass: 2,
    code: 'PASS_2_SCULPTED_PBR',
    name: 'Sculpted Aero Baseline',
    summary: '1:1 sculpted mesh upgraded with physically coupled 5-channel 1024px aerospace PBR.',
    targetTriangles: '4,500 - 21,000',
    textureResolution: 1024,
    pbrChannels: 5,
    subdivIterations: 0,
    features: ['5-channel 1024px PBR (Albedo/Normal/Roughness/Metalness/AO)', 'GPU LEADR']
  },
  3: {
    pass: 3,
    code: 'PASS_3_SUBDIV_COCKPIT_PROPULSION',
    name: 'Subdivision + Cockpit Interior + Multi-Petal Iris Nozzles',
    summary: 'Curvature-preserving Phong/Hermite subdivision, clear iridescent canopy with full 3D cockpit/pilot/HUD/MFDs, 20-24 petal nozzles & 24-blade spinning fans.',
    targetTriangles: '55,000 - 95,000',
    textureResolution: 1024,
    pbrChannels: 5,
    subdivIterations: 1,
    features: [
      'Phong/Hermite smooth triangle subdivision (box-clamped)',
      'Translucent iridescent canopy + 3D cockpit coaming, ejection seat(s), pilot(s), HUD & MFDs',
      '20-24 petal titanium iris nozzles, inner ceramic flaps, flameholders & 24-blade intake fans'
    ]
  },
  4: {
    pass: 4,
    code: 'PASS_4_HARDWARE_ORDNANCE_RIVETS',
    name: 'Hard-Surface Structural Sub-Assemblies + 3D Instanced Fasteners/Rivets',
    summary: 'Aerodynamic flap canoes, refueling slipway, sensor/antenna suites, AIM-9X/AIM-120 ordnance, nav/strobe/EL slime lights, and 3,500-5,500 flush 3D rivets.',
    targetTriangles: '120,000 - 240,000',
    textureResolution: 1024,
    pbrChannels: 5,
    subdivIterations: 1,
    features: [
      'Flap track canoes, hinge actuators, UARRSI refueling slipway, sensor/probe suites',
      '3D AIM-9X Sidewinder & AIM-120 AMRAAM missiles + LAU launch rails',
      'Nav lights, animated anti-collision strobes & green EL formation slime strips',
      '3,500 - 5,500 surface-sampled flush 3D instanced metallic rivets'
    ]
  },
  5: {
    pass: 5,
    code: 'PASS_5_HERO_CINEMA_2K_MICRO_DETAIL',
    name: 'Hero Cinema 2048x2048 5-Channel PBR + Micro-Normal Stacking + Hero Subdiv',
    summary: 'Hero second-pass curvature subdivision (150K-340K+ tris), 2048x2048 5-channel photographic aerospace PBR, 16x tiled micro-grain normal stacking & GPU LEADR.',
    targetTriangles: '150,000 - 340,000+',
    textureResolution: 2048,
    pbrChannels: 6,
    subdivIterations: 2,
    features: [
      'Second-iteration hero Phong subdivision (up to 75x B-2A, 11-20x fleet-wide)',
      '2048x2048 5-channel PBR (Albedo, Sobel Normal, Roughness, Metalness, Cavity AO)',
      '512x512 16x tiled brushed-metal micro-normal stacking + GPU dFdx/dFdy LEADR',
      '70+ discrete 3D structural sub-assemblies & 3,500-5,500 flush 3D fasteners'
    ]
  }
};

// ---------------------------------------------------------------------------
// Shared Canvas Textures (HUD Reticle & MFD Avionics Screens, Cached Once)
// ---------------------------------------------------------------------------

let CACHED_HUD_TEX = null;
let CACHED_MFD_TEX = null;
let CACHED_RIVET_GEO = null;

function getHUDReticleTexture() {
  if (CACHED_HUD_TEX) return CACHED_HUD_TEX;
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, 512, 512);

  // Subtle holographic green edge glow tint + razor-crisp phosphor pitch ladder
  ctx.fillStyle = 'rgba(32, 240, 128, 0.14)';
  ctx.fillRect(0, 0, 512, 512);
  ctx.strokeStyle = 'rgba(84, 255, 160, 0.98)';
  ctx.fillStyle = 'rgba(84, 255, 160, 0.98)';
  ctx.lineWidth = 5;

  // Outer HUD glass rim trace
  ctx.strokeRect(10, 10, 492, 492);

  // Heading tape at top
  ctx.beginPath();
  ctx.moveTo(96, 74);
  ctx.lineTo(416, 74);
  ctx.stroke();
  for (let x = 112; x <= 400; x += 36) {
    ctx.beginPath();
    ctx.moveTo(x, 74);
    ctx.lineTo(x, 56);
    ctx.stroke();
  }
  ctx.font = '700 24px monospace';
  ctx.textAlign = 'center';
  ctx.fillText('270   280   290', 256, 44);

  // Horizon & pitch ladder rungs
  for (let i = -2; i <= 2; i++) {
    const y = 256 + i * 54;
    const w = i === 0 ? 138 : 88;
    const gap = 36;
    ctx.lineWidth = i === 0 ? 6 : 4;
    ctx.beginPath();
    ctx.moveTo(256 - w, y);
    ctx.lineTo(256 - gap, y);
    ctx.moveTo(256 + gap, y);
    ctx.lineTo(256 + w, y);
    ctx.stroke();
    if (i !== 0) {
      const tick = i < 0 ? 14 : -14;
      ctx.beginPath();
      ctx.moveTo(256 - w, y);
      ctx.lineTo(256 - w, y + tick);
      ctx.moveTo(256 + w, y);
      ctx.lineTo(256 + w, y + tick);
      ctx.stroke();
    }
  }

  // Flight Path Marker (velocity vector)
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.arc(256, 256, 18, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(218, 256); ctx.lineTo(238, 256);
  ctx.moveTo(274, 256); ctx.lineTo(294, 256);
  ctx.moveTo(256, 220); ctx.lineTo(256, 238);
  ctx.stroke();

  // Airspeed & Altitude vertical ladders
  ctx.lineWidth = 4;
  ctx.strokeRect(24, 152, 78, 210);
  ctx.strokeRect(410, 152, 78, 210);
  ctx.font = '700 22px monospace';
  ctx.textAlign = 'left';
  ctx.fillText('M1.85', 28, 136);
  ctx.fillText('42.5K', 412, 136);
  ctx.fillText('AOA 4', 28, 398);
  ctx.fillText('G 1.0', 414, 398);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  CACHED_HUD_TEX = tex;
  return tex;
}

function getMFDScreenTexture() {
  if (CACHED_MFD_TEX) return CACHED_MFD_TEX;
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 256;
  const ctx = c.getContext('2d');

  ctx.fillStyle = '#051015';
  ctx.fillRect(0, 0, 512, 256);

  // Left MFD: Tactical AESA Radar Scope
  ctx.strokeStyle = '#26f094';
  ctx.lineWidth = 3;
  ctx.strokeRect(10, 10, 236, 236);
  for (let r = 42; r <= 168; r += 42) {
    ctx.strokeStyle = 'rgba(38, 240, 148, 0.40)';
    ctx.beginPath();
    ctx.arc(128, 226, r, Math.PI * 1.15, Math.PI * 1.85);
    ctx.stroke();
  }
  ctx.strokeStyle = 'rgba(64, 230, 255, 0.90)';
  ctx.beginPath();
  ctx.moveTo(128, 226);
  ctx.lineTo(192, 62);
  ctx.stroke();
  ctx.fillStyle = '#3ef0ff';
  ctx.fillRect(92, 82, 12, 12);
  ctx.fillRect(156, 114, 12, 12);
  ctx.fillStyle = '#26f094';
  ctx.font = '700 17px monospace';
  ctx.fillText('AESA RDR 80NM', 22, 34);

  // Right MFD: Artificial Horizon + Engine Telemetry Bars
  ctx.strokeStyle = '#3cd0ff';
  ctx.lineWidth = 3;
  ctx.strokeRect(266, 10, 236, 236);
  ctx.fillStyle = 'rgba(24, 106, 168, 0.55)';
  ctx.fillRect(276, 48, 128, 72);
  ctx.fillStyle = 'rgba(98, 66, 36, 0.55)';
  ctx.fillRect(276, 120, 128, 72);
  ctx.strokeStyle = '#52ff9e';
  ctx.beginPath();
  ctx.moveTo(276, 120);
  ctx.lineTo(404, 120);
  ctx.stroke();

  const bars = [0.88, 0.86, 0.74, 0.62];
  for (let i = 0; i < bars.length; i++) {
    const bx = 420 + i * 19;
    const bh = Math.round(bars[i] * 140);
    ctx.fillStyle = i < 2 ? '#26f094' : '#f7bd34';
    ctx.fillRect(bx, 198 - bh, 12, bh);
  }
  ctx.fillStyle = '#3cd0ff';
  ctx.font = '700 16px monospace';
  ctx.fillText('ADI / ENG SYS', 276, 34);
  ctx.fillText('FUEL 94%  EGT OK', 276, 228);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  CACHED_MFD_TEX = tex;
  return tex;
}

/**
 * Custom smooth 16-segment flush countersunk aerospace fastener head (16 triangles,
 * authentic 13mm diameter x 2.2mm flush dome profile, smooth radial normals).
 */
function getMicroRivetGeometry() {
  if (CACHED_RIVET_GEO) return CACHED_RIVET_GEO;
  const segs = 16;
  const radius = 0.0068;
  const height = 0.0022;
  const positions = [0, height, 0];
  const normals = [0, 1, 0];
  const uvs = [0.5, 0.5];
  const indices = [];

  for (let i = 0; i <= segs; i++) {
    const theta = (i / segs) * Math.PI * 2.0;
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    positions.push(c * radius, 0.0, s * radius);
    const ny = 0.78;
    const nr = Math.sqrt(1.0 - ny * ny);
    normals.push(c * nr, ny, s * nr);
    uvs.push(0.5 + c * 0.5, 0.5 + s * 0.5);
  }

  for (let i = 1; i <= segs; i++) {
    indices.push(0, i + 1, i);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeBoundingSphere();
  CACHED_RIVET_GEO = geo;
  return geo;
}

// ---------------------------------------------------------------------------
// Curvature-Preserving Phong / Hermite Midpoint Triangle Subdivision (4x/iter)
// ---------------------------------------------------------------------------

/**
 * Real midpoint + Phong/Hermite curvature-preserving triangle subdivision.
 * Splits every triangle into 4 smooth curved sub-triangles (4x per iteration,
 * 16x at 2 iterations), preserving sharp trailing edges/chines via crease
 * attenuation AND clamping to original bounding box (0.000% Box3 drift!).
 */
export function subdivideSmoothBufferGeometry(geometry, iterations = 1, options = {}) {
  const iters = Math.max(0, Math.min(3, Math.floor(iterations)));
  if (!geometry || !geometry.attributes || !geometry.attributes.position) {
    return geometry;
  }
  if (iters === 0) {
    return geometry.clone();
  }

  const alpha = options.curvatureAlpha ?? 0.44;
  const maxDispFrac = options.maxDisplacementFraction ?? 0.050;
  const creaseMinCos = options.creaseMinCos ?? 0.32;
  const creaseMaxCos = options.creaseMaxCos ?? 0.86;
  const clampBounds = options.clampToOriginalBounds !== false;

  let workGeo = geometry.clone();
  if (!workGeo.attributes.normal) {
    workGeo.computeVertexNormals();
  }
  workGeo.computeBoundingBox();
  const bMin = workGeo.boundingBox.min;
  const bMax = workGeo.boundingBox.max;
  const minX = bMin.x, minY = bMin.y, minZ = bMin.z;
  const maxX = bMax.x, maxY = bMax.y, maxZ = bMax.z;

  let pos = new Float32Array(workGeo.attributes.position.array);
  let norm = new Float32Array(workGeo.attributes.normal.array);
  const hasUV = Boolean(workGeo.attributes.uv);
  let uv = hasUV ? new Float32Array(workGeo.attributes.uv.array) : null;

  let idxArr;
  if (workGeo.index) {
    idxArr = new Uint32Array(workGeo.index.array);
  } else {
    const vCount = pos.length / 3;
    idxArr = new Uint32Array(vCount);
    for (let i = 0; i < vCount; i++) idxArr[i] = i;
  }

  for (let pass = 0; pass < iters; pass++) {
    const oldVertCount = pos.length / 3;
    const triCount = Math.floor(idxArr.length / 3);
    const maxNewVerts = oldVertCount + triCount * 3;

    const nextPos = new Float32Array(maxNewVerts * 3);
    const nextNorm = new Float32Array(maxNewVerts * 3);
    const nextUV = hasUV ? new Float32Array(maxNewVerts * 2) : null;
    const nextIdx = new Uint32Array(triCount * 12);

    nextPos.set(pos, 0);
    nextNorm.set(norm, 0);
    if (hasUV) nextUV.set(uv, 0);

    let nextV = oldVertCount;
    const edgeCache = new Map();
    const stride = oldVertCount + 1;

    const getMidpoint = (a, b) => {
      const lo = a < b ? a : b;
      const hi = a < b ? b : a;
      const key = lo * stride + hi;
      const existing = edgeCache.get(key);
      if (existing !== undefined) return existing;

      const pa = a * 3;
      const pb = b * 3;
      const ax = pos[pa], ay = pos[pa + 1], az = pos[pa + 2];
      const bx = pos[pb], by = pos[pb + 1], bz = pos[pb + 2];

      const mx = 0.5 * (ax + bx);
      const my = 0.5 * (ay + by);
      const mz = 0.5 * (az + bz);

      const nax = norm[pa], nay = norm[pa + 1], naz = norm[pa + 2];
      const nbx = norm[pb], nby = norm[pb + 1], nbz = norm[pb + 2];

      const cosAng = nax * nbx + nay * nby + naz * nbz;
      let px = mx;
      let py = my;
      let pz = mz;

      if (cosAng > creaseMinCos && alpha > 0.0) {
        let t = (cosAng - creaseMinCos) / (creaseMaxCos - creaseMinCos);
        if (t > 1.0) t = 1.0;
        const localAlpha = alpha * t * t * (3.0 - 2.0 * t);

        // Project midpoint M onto tangent planes at P_a and P_b (Phong tessellation)
        const dA = (mx - ax) * nax + (my - ay) * nay + (mz - az) * naz;
        const dB = (mx - bx) * nbx + (my - by) * nby + (mz - bz) * nbz;
        let dx = -0.5 * (dA * nax + dB * nbx);
        let dy = -0.5 * (dA * nay + dB * nby);
        let dz = -0.5 * (dA * naz + dB * nbz);

        const edgeLen = Math.hypot(bx - ax, by - ay, bz - az);
        const dispLen = Math.hypot(dx, dy, dz);
        const maxDisp = edgeLen * maxDispFrac;
        if (dispLen > maxDisp && dispLen > 1e-8) {
          const scale = maxDisp / dispLen;
          dx *= scale;
          dy *= scale;
          dz *= scale;
        }

        px = mx + localAlpha * dx;
        py = my + localAlpha * dy;
        pz = mz + localAlpha * dz;

        if (clampBounds) {
          if (px < minX) px = minX; else if (px > maxX) px = maxX;
          if (py < minY) py = minY; else if (py > maxY) py = maxY;
          if (pz < minZ) pz = minZ; else if (pz > maxZ) pz = maxZ;
        }
      }

      const vi = nextV++;
      const vo = vi * 3;
      nextPos[vo] = px;
      nextPos[vo + 1] = py;
      nextPos[vo + 2] = pz;

      let nx = nax + nbx;
      let ny = nay + nby;
      let nz = naz + nbz;
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen > 1e-7) {
        nx /= nLen;
        ny /= nLen;
        nz /= nLen;
      } else {
        nx = nax;
        ny = nay;
        nz = naz;
      }
      nextNorm[vo] = nx;
      nextNorm[vo + 1] = ny;
      nextNorm[vo + 2] = nz;

      if (hasUV) {
        const ua = a * 2;
        const ub = b * 2;
        const uo = vi * 2;
        nextUV[uo] = 0.5 * (uv[ua] + uv[ub]);
        nextUV[uo + 1] = 0.5 * (uv[ua + 1] + uv[ub + 1]);
      }

      edgeCache.set(key, vi);
      return vi;
    };

    let outI = 0;
    for (let t = 0; t < triCount; t++) {
      const ti = t * 3;
      const a = idxArr[ti];
      const b = idxArr[ti + 1];
      const c = idxArr[ti + 2];

      const ab = getMidpoint(a, b);
      const bc = getMidpoint(b, c);
      const ca = getMidpoint(c, a);

      nextIdx[outI++] = a;  nextIdx[outI++] = ab; nextIdx[outI++] = ca;
      nextIdx[outI++] = ab; nextIdx[outI++] = b;  nextIdx[outI++] = bc;
      nextIdx[outI++] = ca; nextIdx[outI++] = bc; nextIdx[outI++] = c;
      nextIdx[outI++] = ab; nextIdx[outI++] = bc; nextIdx[outI++] = ca;
    }

    pos = nextPos.subarray(0, nextV * 3);
    norm = nextNorm.subarray(0, nextV * 3);
    if (hasUV) uv = nextUV.subarray(0, nextV * 2);
    idxArr = nextIdx;
  }

  const outGeo = new THREE.BufferGeometry();
  outGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pos), 3));
  outGeo.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(norm), 3));
  if (hasUV) {
    outGeo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(uv), 2));
  }
  const finalVertCount = pos.length / 3;
  if (finalVertCount < 65535) {
    outGeo.setIndex(new THREE.BufferAttribute(new Uint16Array(idxArr), 1));
  } else {
    outGeo.setIndex(new THREE.BufferAttribute(idxArr, 1));
  }
  outGeo.computeVertexNormals();
  outGeo.computeBoundingBox();
  outGeo.computeBoundingSphere();
  workGeo.dispose();
  return outGeo;
}

// ---------------------------------------------------------------------------
// Shared Physical Materials & Subassembly Tagging
// ---------------------------------------------------------------------------

function makeSharedMaterials(id, envMap) {
  const darkMetal = new THREE.MeshPhysicalMaterial({
    color: 0x1c2028,
    metalness: 0.84,
    roughness: 0.34,
    clearcoat: 0.18,
    envMap: envMap || null,
    envMapIntensity: 1.45
  });
  const titanium = new THREE.MeshPhysicalMaterial({
    color: 0x3b414c,
    metalness: 0.90,
    roughness: 0.28,
    clearcoat: 0.24,
    envMap: envMap || null,
    envMapIntensity: 1.65
  });
  // Burnished heat-tempered Inconel / Ti-6Al-4V for variable-area exhaust petals
  const heatTitanium = new THREE.MeshPhysicalMaterial({
    color: 0x38322e,
    metalness: 0.92,
    roughness: 0.30,
    iridescence: 0.42,
    iridescenceIOR: 1.48,
    iridescenceThicknessRange: [210, 360],
    envMap: envMap || null,
    envMapIntensity: 1.72
  });
  const ceramicLiner = new THREE.MeshStandardMaterial({
    color: 0x16181d,
    metalness: 0.22,
    roughness: 0.80,
    envMap: envMap || null,
    envMapIntensity: 0.85
  });
  const cockpitTubMat = new THREE.MeshStandardMaterial({
    color: 0x10141a,
    metalness: 0.22,
    roughness: 0.86
  });
  const seatFabric = new THREE.MeshStandardMaterial({
    color: 0x222830,
    metalness: 0.08,
    roughness: 0.88
  });
  const flightSuit = new THREE.MeshStandardMaterial({
    color: id === 'sr71' ? 0xb8a278 : 0x344036,
    metalness: id === 'sr71' ? 0.22 : 0.08,
    roughness: 0.72
  });
  const helmetShell = new THREE.MeshPhysicalMaterial({
    color: id === 'sr71' ? 0xd8dce2 : id === 'f14' ? 0xcfd6df : 0x272c34,
    metalness: 0.28,
    roughness: 0.22,
    clearcoat: 0.82,
    envMap: envMap || null,
    envMapIntensity: 1.65
  });
  const helmetVisor = new THREE.MeshPhysicalMaterial({
    color: 0x0d1118,
    metalness: 0.88,
    roughness: 0.05,
    clearcoat: 1.0,
    iridescence: 0.75,
    iridescenceIOR: 1.46,
    envMap: envMap || null,
    envMapIntensity: 2.3
  });
  const pullHandleYellow = new THREE.MeshStandardMaterial({
    color: 0xf2c41a,
    emissive: 0x3b2a00,
    emissiveIntensity: 0.25,
    metalness: 0.14,
    roughness: 0.45
  });
  const hudGlass = new THREE.MeshBasicMaterial({
    map: getHUDReticleTexture(),
    color: 0x68ffa2,
    transparent: true,
    opacity: 0.94,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
    side: THREE.DoubleSide
  });
  const mfdMat = new THREE.MeshBasicMaterial({
    map: getMFDScreenTexture(),
    color: 0xffffff
  });
  const flameGlow = new THREE.MeshBasicMaterial({
    color: id === 'f35' ? 0x8be2ff : id === 'b2' ? 0x5b86ff : 0xffaa4c,
    transparent: true,
    opacity: 0.92
  });
  const sapphireLens = new THREE.MeshPhysicalMaterial({
    color: 0x143868,
    emissive: 0x081e3f,
    emissiveIntensity: 0.55,
    metalness: 0.30,
    roughness: 0.04,
    clearcoat: 1.0,
    iridescence: 0.92,
    iridescenceIOR: 1.65,
    envMap: envMap || null,
    envMapIntensity: 2.5
  });
  const missileBody = new THREE.MeshPhysicalMaterial({
    color: 0xcad0d8,
    metalness: 0.32,
    roughness: 0.38,
    clearcoat: 0.22,
    envMap: envMap || null,
    envMapIntensity: 1.4
  });
  const missileDark = new THREE.MeshStandardMaterial({
    color: 0x282e37,
    metalness: 0.72,
    roughness: 0.34
  });
  const navRed = new THREE.MeshStandardMaterial({
    color: 0xff2828,
    emissive: 0xff1e1e,
    emissiveIntensity: 2.6,
    roughness: 0.15
  });
  const navGreen = new THREE.MeshStandardMaterial({
    color: 0x18ff68,
    emissive: 0x14e85c,
    emissiveIntensity: 2.6,
    roughness: 0.15
  });
  const strobeWhite = new THREE.MeshStandardMaterial({
    color: 0xffffff,
    emissive: 0xe8f6ff,
    emissiveIntensity: 3.0,
    roughness: 0.12
  });
  const slimeLight = new THREE.MeshStandardMaterial({
    color: 0x84ff9e,
    emissive: 0x4ee872,
    emissiveIntensity: 1.45,
    roughness: 0.35
  });
  const refuelGlow = new THREE.MeshStandardMaterial({
    color: 0x6ce8ff,
    emissive: 0x38ccf5,
    emissiveIntensity: 1.55,
    roughness: 0.25
  });

  // Crystal-clear physically shaded iridescent aviation canopy glass
  const canopyGlass = new THREE.MeshPhysicalMaterial({
    color: id === 'f22' || id === 'f35' ? 0x846224 : id === 'f14' ? 0x9ecce2 : id === 'b2' ? 0x1b2b40 : 0x26384e,
    emissive: id === 'f22' || id === 'f35' ? 0x1c1203 : 0x040a12,
    emissiveIntensity: 0.20,
    metalness: id === 'f22' || id === 'f35' ? 0.26 : 0.18,
    roughness: 0.03,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    iridescence: id === 'f14' ? 0.40 : 0.95,
    iridescenceIOR: id === 'f22' || id === 'f35' ? 1.52 : 1.44,
    iridescenceThicknessRange: id === 'f22' || id === 'f35' ? [260, 480] : [180, 360],
    reflectivity: 1.0,
    transparent: true,
    opacity: id === 'b2' ? 0.52 : id === 'sr71' ? 0.44 : 0.36,
    depthWrite: false,
    envMap: envMap || null,
    envMapIntensity: 2.6
  });

  // Skin-matched subtle metallic fastener head material (catches grazing sunlight, never bright polka dots!)
  const rivetHex = id === 'sr71' ? 0x2d3545 : id === 'b2' ? 0x2b313c : id === 'f35' ? 0x525a66 : id === 'f22' ? 0x687280 : 0x7b8591;
  const rivetMat = new THREE.MeshPhysicalMaterial({
    color: rivetHex,
    metalness: 0.88,
    roughness: 0.26,
    clearcoat: 0.16,
    envMap: envMap || null,
    envMapIntensity: 1.55
  });

  return {
    darkMetal,
    titanium,
    heatTitanium,
    ceramicLiner,
    cockpitTubMat,
    seatFabric,
    flightSuit,
    helmetShell,
    helmetVisor,
    pullHandleYellow,
    hudGlass,
    mfdMat,
    flameGlow,
    sapphireLens,
    missileBody,
    missileDark,
    navRed,
    navGreen,
    strobeWhite,
    slimeLight,
    refuelGlow,
    canopyGlass,
    rivetMat
  };
}

function tagSubassembly(obj, name) {
  obj.name = name;
  obj.userData = obj.userData || {};
  obj.userData.isSubassembly = true;
  return obj;
}

// ---------------------------------------------------------------------------
// Pass 3A: Sculpted 3D Cockpit Interior (Zero Fuselage Interpenetration!)
// ---------------------------------------------------------------------------

function buildEjectionSeatAndPilot(mats, scale = 1.0, seatLabel = 'pilot') {
  const g = tagSubassembly(new THREE.Group(), `sub_seat_pilot_${seatLabel}`);

  // Dual vertical CNC catapult guide rails
  const railGeo = new THREE.CylinderGeometry(0.020 * scale, 0.022 * scale, 0.56 * scale, 16);
  for (const side of [-1, 1]) {
    const rail = new THREE.Mesh(railGeo, mats.titanium);
    rail.position.set(side * 0.15 * scale, 0.24 * scale, 0.12 * scale);
    rail.rotation.x = -0.22;
    g.add(rail);
  }

  // Sculpted ACES II seat backrest & headrest box
  const back = new THREE.Mesh(new THREE.BoxGeometry(0.34 * scale, 0.46 * scale, 0.09 * scale), mats.seatFabric);
  back.position.set(0, 0.20 * scale, 0.09 * scale);
  back.rotation.x = -0.22;
  g.add(back);

  const headBox = new THREE.Mesh(new THREE.BoxGeometry(0.24 * scale, 0.18 * scale, 0.13 * scale), mats.darkMetal);
  headBox.position.set(0, 0.45 * scale, 0.14 * scale);
  headBox.rotation.x = -0.18;
  g.add(headBox);

  // Signature yellow/black overhead ejection pull handle loop
  const pullLoop = new THREE.Mesh(new THREE.TorusGeometry(0.044 * scale, 0.010 * scale, 16, 24), mats.pullHandleYellow);
  pullLoop.position.set(0, 0.54 * scale, 0.08 * scale);
  pullLoop.rotation.x = Math.PI * 0.35;
  g.add(pullLoop);

  // Sculpted 3D Pilot: torso, broad shoulders, harness straps, helmet, dark mirrored visor, O2 mask & hose
  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.14 * scale, 0.16 * scale, 0.30 * scale, 24), mats.flightSuit);
  torso.position.set(0, 0.15 * scale, -0.02 * scale);
  torso.rotation.x = -0.16;
  g.add(torso);

  const shoulders = new THREE.Mesh(new THREE.SphereGeometry(0.185 * scale, 24, 16), mats.flightSuit);
  shoulders.scale.set(1.24, 0.56, 0.72);
  shoulders.position.set(0, 0.27 * scale, -0.02 * scale);
  g.add(shoulders);

  const strapGeo = new THREE.BoxGeometry(0.040 * scale, 0.24 * scale, 0.02 * scale);
  for (const side of [-1, 1]) {
    const strap = new THREE.Mesh(strapGeo, mats.darkMetal);
    strap.position.set(side * 0.088 * scale, 0.21 * scale, -0.12 * scale);
    strap.rotation.x = -0.20;
    g.add(strap);
  }

  // Sculpted HGU-55 / JHMCS helmet shell
  const helmet = new THREE.Mesh(new THREE.SphereGeometry(0.135 * scale, 32, 24), mats.helmetShell);
  helmet.scale.set(0.95, 1.04, 1.08);
  helmet.position.set(0, 0.43 * scale, -0.02 * scale);
  g.add(helmet);

  // Dark mirrored tactical visor dome facing forward (-Z)
  const visor = new THREE.Mesh(
    new THREE.SphereGeometry(0.138 * scale, 28, 20, -Math.PI * 0.44, Math.PI * 0.88, Math.PI * 0.22, Math.PI * 0.40),
    mats.helmetVisor
  );
  visor.rotation.y = Math.PI;
  visor.position.set(0, 0.43 * scale, -0.025 * scale);
  g.add(visor);

  // Oxygen mask cone + curved breathing hose
  const mask = new THREE.Mesh(new THREE.ConeGeometry(0.048 * scale, 0.095 * scale, 20), mats.darkMetal);
  mask.rotation.x = -Math.PI * 0.56;
  mask.position.set(0, 0.37 * scale, -0.15 * scale);
  g.add(mask);

  const hoseCurve = new THREE.CatmullRomCurve3([
    new THREE.Vector3(0, 0.35 * scale, -0.17 * scale),
    new THREE.Vector3(0.075 * scale, 0.29 * scale, -0.18 * scale),
    new THREE.Vector3(0.11 * scale, 0.20 * scale, -0.13 * scale)
  ]);
  const hose = new THREE.Mesh(new THREE.TubeGeometry(hoseCurve, 16, 0.015 * scale, 16, false), mats.darkMetal);
  g.add(hose);

  return g;
}

/**
 * Sleek horizontal low-profile dark glare shield, glowing rearward-facing MFD screens,
 * center/side flight controls, and prominent glowing green Holographic HUD Combiner Glass!
 */
function buildAvionicsConsoleAndHUD(mats, scale = 1.0, includeHUD = true, label = 'fwd') {
  const g = tagSubassembly(new THREE.Group(), `sub_avionics_hud_${label}`);

  // Sleek low-profile horizontal glare shield hood (oriented cleanly across X width, Z depth)
  const hood = new THREE.Mesh(new THREE.BoxGeometry(0.62 * scale, 0.14 * scale, 0.46 * scale), mats.cockpitTubMat);
  hood.position.set(0, 0.10 * scale, -0.02 * scale);
  hood.rotation.x = 0.14;
  g.add(hood);

  // Curved anti-glare brow ridge along top edge of dash
  const brow = new THREE.Mesh(new THREE.CylinderGeometry(0.045 * scale, 0.055 * scale, 0.62 * scale, 20), mats.darkMetal);
  brow.rotation.z = Math.PI * 0.5;
  brow.position.set(0, 0.18 * scale, 0.18 * scale);
  g.add(brow);

  // Dual glowing green/cyan MFD instrument displays facing pilot (+Z)
  const mfdPanel = new THREE.Mesh(new THREE.PlaneGeometry(0.50 * scale, 0.19 * scale), mats.mfdMat);
  mfdPanel.position.set(0, 0.09 * scale, 0.22 * scale);
  mfdPanel.rotation.x = -0.22;
  g.add(mfdPanel);

  // Flight control stick & left throttle quadrant
  const stick = new THREE.Mesh(new THREE.CylinderGeometry(0.014 * scale, 0.018 * scale, 0.22 * scale, 16), mats.darkMetal);
  stick.position.set(0.18 * scale, 0.04 * scale, 0.42 * scale);
  stick.rotation.x = 0.18;
  g.add(stick);

  const throttle = new THREE.Mesh(new THREE.BoxGeometry(0.065 * scale, 0.08 * scale, 0.11 * scale), mats.darkMetal);
  throttle.position.set(-0.24 * scale, 0.06 * scale, 0.40 * scale);
  g.add(throttle);

  // Glowing Emerald Holographic HUD Combiner Glass perched cleanly ABOVE glare shield!
  if (includeHUD) {
    const hudMount = tagSubassembly(new THREE.Group(), `sub_hud_combiner_${label}`);
    hudMount.position.set(0, 0.28 * scale, 0.02 * scale);

    const glass = new THREE.Mesh(new THREE.PlaneGeometry(0.24 * scale, 0.22 * scale), mats.hudGlass);
    glass.rotation.x = -0.58; // tilted 35 deg back toward pilot so clearly legible from 3/4 views!
    hudMount.add(glass);

    const armGeo = new THREE.CylinderGeometry(0.009 * scale, 0.011 * scale, 0.23 * scale, 16);
    for (const side of [-1, 1]) {
      const arm = new THREE.Mesh(armGeo, mats.titanium);
      arm.position.set(side * 0.125 * scale, -0.01 * scale, 0.0);
      arm.rotation.x = -0.58;
      hudMount.add(arm);
    }

    const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.068 * scale, 0.078 * scale, 0.036 * scale, 24), mats.sapphireLens);
    lens.position.set(0, -0.09 * scale, 0.02 * scale);
    hudMount.add(lens);

    g.add(hudMount);
  }

  return g;
}

/**
 * Contoured dark elliptical cockpit coaming well & sill rim that sits cleanly flush
 * over the fuselage dorsal crown so zero light fuselage skin cuts through the cockpit!
 */
function buildContouredCockpitCoaming(mats, rx, rz, yFloor, zCenter, bowMode = 'frameless', yArch = 1.38) {
  const g = tagSubassembly(new THREE.Group(), 'sub_canopy_cnc_coaming');

  // Dark matte elliptical floor & coaming deck covering fuselage crown inside canopy footprint
  const deckGeo = new THREE.CylinderGeometry(rx * 0.96, rx * 0.98, 0.08, 36);
  deckGeo.scale(1.0, 1.0, rz / rx);
  const deck = new THREE.Mesh(deckGeo, mats.cockpitTubMat);
  deck.position.set(0, yFloor, zCenter);
  g.add(deck);

  // Sculpted dark metallic elliptical canopy sill bezel ring hugging the glass perimeter
  const sillGeo = new THREE.TorusGeometry(rx * 0.96, 0.036, 16, 48);
  sillGeo.rotateX(Math.PI * 0.5);
  sillGeo.scale(1.0, 1.0, rz / rx);
  const sill = new THREE.Mesh(sillGeo, mats.darkMetal);
  sill.position.set(0, yFloor + 0.035, zCenter);
  g.add(sill);

  // Port & starboard dark avionics side consoles hugging inside sill
  const consoleGeo = new THREE.BoxGeometry(rx * 0.22, 0.12, rz * 1.18);
  for (const side of [-1, 1]) {
    const con = new THREE.Mesh(consoleGeo, mats.cockpitTubMat);
    con.position.set(side * rx * 0.72, yFloor + 0.07, zCenter);
    g.add(con);
  }

  // Authentic aircraft-specific CNC canopy bow arch(es) hugging strictly INSIDE the glass profile
  if (bowMode === 'f14_tandem') {
    for (const zFrac of [-0.36, 0.06]) {
      const zOff = zFrac * rz;
      const localScale = Math.sqrt(Math.max(0.25, 1.0 - zFrac * zFrac));
      const wArch = rx * localScale * 0.97;
      const hArch = (yArch - yFloor) * localScale * 0.97;
      const arch = new THREE.Mesh(new THREE.TorusGeometry(wArch, 0.026, 16, 32, Math.PI), mats.darkMetal);
      arch.scale.set(1.0, hArch / wArch, 1.0);
      arch.position.set(0, yFloor + 0.03, zCenter + zOff);
      g.add(arch);
    }
  } else if (bowMode === 'f35_bow') {
    const zFrac = -0.22;
    const localScale = Math.sqrt(1.0 - zFrac * zFrac);
    const wArch = rx * localScale * 0.96;
    const hArch = (yArch - yFloor) * localScale * 0.95;
    const arch = new THREE.Mesh(new THREE.TorusGeometry(wArch, 0.022, 16, 32, Math.PI), mats.darkMetal);
    arch.scale.set(1.0, hArch / wArch, 1.0);
    arch.position.set(0, yFloor + 0.02, zCenter + zFrac * rz);
    g.add(arch);
  }

  // Dual hydraulic canopy lift pistons tucked neatly inside rear coaming
  const pistonGeo = new THREE.CylinderGeometry(0.018, 0.022, 0.44, 16);
  for (const side of [-1, 1]) {
    const p = new THREE.Mesh(pistonGeo, mats.titanium);
    p.position.set(side * rx * 0.42, yFloor + 0.14, zCenter + rz * 0.50);
    p.rotation.x = 0.85;
    g.add(p);
  }

  return g;
}

function buildCockpitAssembly(id, mats) {
  const root = tagSubassembly(new THREE.Group(), `sub_cockpit_interior_${id}`);

  if (id === 'sr71') {
    // Tandem 2-seat Blackbird cockpit (Front Pilot z=-10.05, Rear RSO z=-7.85)
    root.add(buildContouredCockpitCoaming(mats, 0.46, 1.10, 0.94, -10.05, 'frameless', 1.26));
    root.add(buildContouredCockpitCoaming(mats, 0.42, 0.78, 0.96, -7.85, 'frameless', 1.24));

    const pilot = buildEjectionSeatAndPilot(mats, 0.56, 'sr71_pilot');
    pilot.position.set(0, 0.96, -9.85);
    root.add(pilot);

    const rso = buildEjectionSeatAndPilot(mats, 0.54, 'sr71_rso');
    rso.position.set(0, 0.98, -7.75);
    root.add(rso);

    const fwdAv = buildAvionicsConsoleAndHUD(mats, 0.56, true, 'sr71_fwd');
    fwdAv.position.set(0, 0.99, -10.42);
    root.add(fwdAv);

    const rsoAv = buildAvionicsConsoleAndHUD(mats, 0.52, false, 'sr71_rso');
    rsoAv.position.set(0, 1.00, -8.25);
    root.add(rsoAv);
  } else if (id === 'f22') {
    // Single-seat F-22A frameless gold-ITO bubble canopy (canopy center y=0.86, z=-4.15, rx=0.638, rz=2.16)
    // Dorsal fuselage crown passes around y ~ 0.86..0.90 -> coaming sits flush at y = 0.88!
    root.add(buildContouredCockpitCoaming(mats, 0.58, 1.88, 0.88, -4.15, 'frameless', 1.42));

    const pilot = buildEjectionSeatAndPilot(mats, 0.78, 'f22_pilot');
    pilot.position.set(0, 0.94, -3.96);
    root.add(pilot);

    const av = buildAvionicsConsoleAndHUD(mats, 0.80, true, 'f22_fwd');
    av.position.set(0, 0.96, -4.82);
    root.add(av);
  } else if (id === 'f35') {
    // Single-seat F-35A canopy (center y=0.86, z=-3.55, rx=0.571, rz=1.73)
    root.add(buildContouredCockpitCoaming(mats, 0.52, 1.52, 0.88, -3.55, 'f35_bow', 1.35));

    const pilot = buildEjectionSeatAndPilot(mats, 0.72, 'f35_pilot');
    pilot.position.set(0, 0.93, -3.40);
    root.add(pilot);

    const av = buildAvionicsConsoleAndHUD(mats, 0.74, true, 'f35_fwd');
    av.position.set(0, 0.95, -4.16);
    root.add(av);
  } else if (id === 'b2') {
    // Side-by-side 2-seat B-2A stealth bomber flight deck behind 4 recessed panes!
    const deck = new THREE.Mesh(new THREE.BoxGeometry(2.15, 0.18, 1.85), mats.cockpitTubMat);
    deck.position.set(0, 1.72, -6.15);
    root.add(tagSubassembly(deck, 'sub_b2_flight_deck_floor'));

    for (const side of [-1, 1]) {
      const crew = buildEjectionSeatAndPilot(mats, 0.82, side < 0 ? 'b2_pilot' : 'b2_cmdr');
      crew.position.set(side * 0.54, 1.82, -6.08);
      root.add(crew);

      const av = buildAvionicsConsoleAndHUD(mats, 0.76, true, side < 0 ? 'b2_left' : 'b2_right');
      av.position.set(side * 0.54, 1.92, -6.76);
      root.add(av);
    }

    const pedestal = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.34, 0.76), mats.darkMetal);
    pedestal.position.set(0, 1.86, -6.35);
    root.add(tagSubassembly(pedestal, 'sub_b2_throttle_quadrant'));

    // 4 CNC beveled radar-aligned frames around B-2A recessed windshield panes
    const frameGrp = tagSubassembly(new THREE.Group(), 'sub_b2_windshield_frames');
    const paneCfgs = [
      { x: -0.92, z: -6.72, rotY: 0.36, rotX: -0.34, w: 0.94, h: 0.48 },
      { x: -0.34, z: -7.12, rotY: 0.12, rotX: -0.36, w: 0.84, h: 0.50 },
      { x: 0.34,  z: -7.12, rotY: -0.12, rotX: -0.36, w: 0.84, h: 0.50 },
      { x: 0.92,  z: -6.72, rotY: -0.36, rotX: -0.34, w: 0.94, h: 0.48 }
    ];
    for (const pc of paneCfgs) {
      const f = new THREE.Group();
      f.position.set(pc.x, 2.32, pc.z);
      f.rotation.set(pc.rotX, pc.rotY, 0);
      const topBar = new THREE.Mesh(new THREE.BoxGeometry(pc.w + 0.06, 0.045, 0.10), mats.darkMetal);
      topBar.position.y = pc.h * 0.5;
      const botBar = new THREE.Mesh(new THREE.BoxGeometry(pc.w + 0.06, 0.045, 0.10), mats.darkMetal);
      botBar.position.y = -pc.h * 0.5;
      const sideL = new THREE.Mesh(new THREE.BoxGeometry(0.045, pc.h + 0.04, 0.10), mats.darkMetal);
      sideL.position.x = -pc.w * 0.5;
      const sideR = new THREE.Mesh(new THREE.BoxGeometry(0.045, pc.h + 0.04, 0.10), mats.darkMetal);
      sideR.position.x = pc.w * 0.5;
      f.add(topBar, botBar, sideL, sideR);
      frameGrp.add(f);
    }
    root.add(frameGrp);
  } else {
    // F-14D Super Tomcat tandem 2-seat bubble cockpit (center y=0.92, z=-3.95, rx=0.605, rz=2.268)
    root.add(buildContouredCockpitCoaming(mats, 0.55, 2.02, 0.90, -3.95, 'f14_tandem', 1.44));

    const pilot = buildEjectionSeatAndPilot(mats, 0.76, 'f14_pilot');
    pilot.position.set(0, 0.94, -4.60);
    root.add(pilot);

    const rio = buildEjectionSeatAndPilot(mats, 0.76, 'f14_rio');
    rio.position.set(0, 0.96, -3.22);
    root.add(rio);

    const fwdAv = buildAvionicsConsoleAndHUD(mats, 0.76, true, 'f14_pilot');
    fwdAv.position.set(0, 0.98, -5.32);
    root.add(fwdAv);

    const rioAv = buildAvionicsConsoleAndHUD(mats, 0.74, false, 'f14_rio');
    rioAv.position.set(0, 1.00, -3.92);
    root.add(rioAv);
  }

  return root;
}

// ---------------------------------------------------------------------------
// Pass 3B: Multi-Petal Variable-Area Exhaust Nozzles & 24-Blade Intake Fans
// ---------------------------------------------------------------------------

function buildCompressorFan(radius, mats, bladeCount = 24, label = 'fan') {
  const outer = tagSubassembly(new THREE.Group(), `sub_intake_fan_${label}`);
  const rotor = new THREE.Group();
  rotor.name = `rotor_${label}`;

  const cone = new THREE.Mesh(new THREE.ConeGeometry(radius * 0.25, radius * 0.48, 24), mats.titanium);
  cone.rotation.x = -Math.PI * 0.5;
  cone.position.z = -radius * 0.16;
  rotor.add(cone);

  const hub = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.27, radius * 0.27, radius * 0.16, 24), mats.darkMetal);
  hub.rotation.x = Math.PI * 0.5;
  rotor.add(hub);

  const bladeGeo = new THREE.BoxGeometry(radius * 0.14, radius * 0.74, radius * 0.024, 2, 4, 1);
  for (let i = 0; i < bladeCount; i++) {
    const ang = (i / bladeCount) * Math.PI * 2.0;
    const holder = new THREE.Group();
    holder.rotation.z = ang;
    const blade = new THREE.Mesh(bladeGeo, mats.titanium);
    blade.position.y = radius * 0.58;
    blade.rotation.y = 0.52;
    holder.add(blade);
    rotor.add(holder);
  }

  const shroud = new THREE.Mesh(new THREE.TorusGeometry(radius * 0.96, radius * 0.044, 16, 32), mats.darkMetal);
  outer.add(shroud);
  outer.add(rotor);

  return { group: outer, rotor };
}

function buildMultiPetalNozzle(rFront, rRear, length, petalCount, mats, label = 'nozzle') {
  const g = tagSubassembly(new THREE.Group(), `sub_iris_nozzle_${label}`);

  const syncRing = new THREE.Mesh(new THREE.TorusGeometry(rFront * 1.005, rFront * 0.038, 16, 48), mats.darkMetal);
  syncRing.position.z = length * 0.14;
  g.add(syncRing);

  const petalWidth = (Math.PI * 2.0 * rFront / petalCount) * 1.10;
  const tiltAngle = Math.atan2(rFront - rRear, length);

  const outerPetalGeo = new THREE.BoxGeometry(petalWidth, 0.024, length * 0.94, 2, 1, 4);
  const innerFlapGeo = new THREE.BoxGeometry(petalWidth * 0.84, 0.020, length * 0.88, 2, 1, 3);
  const actuatorGeo = new THREE.CylinderGeometry(0.013, 0.016, length * 0.54, 16);
  actuatorGeo.rotateX(Math.PI * 0.5);

  for (let i = 0; i < petalCount; i++) {
    const ang = (i / petalCount) * Math.PI * 2.0;
    const pHolder = new THREE.Group();
    pHolder.rotation.z = ang;

    const stagger = (i & 1) ? 0.010 : 0.0;
    const rMid = 0.5 * (rFront + rRear);

    const outerPetal = new THREE.Mesh(outerPetalGeo, (i & 1) ? mats.heatTitanium : mats.titanium);
    outerPetal.position.set(0, rMid + stagger, length * 0.50);
    outerPetal.rotation.x = tiltAngle;
    pHolder.add(outerPetal);

    const innerFlap = new THREE.Mesh(innerFlapGeo, mats.ceramicLiner);
    innerFlap.position.set(0, rMid - 0.042, length * 0.48);
    innerFlap.rotation.x = tiltAngle * 1.12;
    pHolder.add(innerFlap);

    const act = new THREE.Mesh(actuatorGeo, mats.darkMetal);
    act.position.set(0, rFront * 0.97, length * 0.28);
    act.rotation.x = tiltAngle * 0.75;
    pHolder.add(act);

    g.add(pHolder);
  }

  const fhGroup = tagSubassembly(new THREE.Group(), `sub_flameholder_${label}`);
  fhGroup.position.z = length * 0.16;
  const ringOuter = new THREE.Mesh(new THREE.TorusGeometry(rRear * 0.68, 0.026, 16, 36), mats.flameGlow);
  const ringInner = new THREE.Mesh(new THREE.TorusGeometry(rRear * 0.36, 0.020, 16, 32), mats.flameGlow);
  fhGroup.add(ringOuter, ringInner);

  const spokeGeo = new THREE.BoxGeometry(0.024, rRear * 1.30, 0.030);
  for (let s = 0; s < 6; s++) {
    const sp = new THREE.Mesh(spokeGeo, mats.heatTitanium);
    sp.rotation.z = (s / 6) * Math.PI;
    fhGroup.add(sp);
  }
  g.add(fhGroup);

  return g;
}

function buildPropulsionAssembly(id, mats, kinematicRefs, spinningFans) {
  const root = tagSubassembly(new THREE.Group(), `sub_propulsion_${id}`);

  if (id === 'sr71') {
    for (const side of [-1, 1]) {
      const nx = side * 4.28;
      const tag = side < 0 ? 'port' : 'stbd';

      const noz = buildMultiPetalNozzle(0.68, 0.59, 1.12, 24, mats, `sr71_j58_${tag}`);
      noz.position.set(nx, -0.04, 13.26);
      root.add(noz);

      const fan = buildCompressorFan(0.68, mats, 24, `sr71_j58_${tag}`);
      fan.group.position.set(nx, -0.04, 1.10);
      root.add(fan.group);
      spinningFans.push(fan.rotor);

      // 16 circumferential J58 bypass ejector louver doors per nacelle
      const doorGeo = new THREE.BoxGeometry(0.15, 0.028, 0.40);
      for (let k = 0; k < 16; k++) {
        const ang = (k / 16) * Math.PI * 2.0;
        const zRing = k < 8 ? 4.4 : 8.6;
        const holder = tagSubassembly(new THREE.Group(), `sub_sr71_louver_${tag}_${k}`);
        holder.position.set(nx, -0.04, zRing);
        holder.rotation.z = ang;
        const door = new THREE.Mesh(doorGeo, mats.heatTitanium);
        door.position.y = 0.822;
        door.rotation.x = 0.08;
        holder.add(door);
        root.add(holder);
      }
    }

    const attachedSpikeRings = [];
    for (let i = 0; i < kinematicRefs.sr71Spikes.length; i++) {
      const sp = kinematicRefs.sr71Spikes[i];
      const bleedGrp = tagSubassembly(new THREE.Group(), `sub_sr71_shock_cone_bleed_${i}`);
      for (const frac of [0.18, 0.36, 0.54, 0.72]) {
        const rad = 0.46 * (1.0 - frac * 0.72) + 0.008;
        const ring = new THREE.Mesh(new THREE.TorusGeometry(rad, 0.011, 16, 36), mats.darkMetal);
        ring.position.z = -1.19 + frac * 2.15;
        bleedGrp.add(ring);
      }
      sp.add(bleedGrp);
      attachedSpikeRings.push({ parent: sp, child: bleedGrp });
    }
    return { root, attached: attachedSpikeRings };
  }

  if (id === 'f22') {
    const attachedNozzles = [];
    for (let i = 0; i < kinematicRefs.f22NozzlePivots.length; i++) {
      const piv = kinematicRefs.f22NozzlePivots[i];
      const tag = i === 0 ? 'port' : 'stbd';
      const kit = tagSubassembly(new THREE.Group(), `sub_f22_2d_tvc_kit_${tag}`);

      const tileGeo = new THREE.BoxGeometry(0.14, 0.030, 0.90);
      for (let t = -3; t <= 3; t++) {
        const tx = t * 0.145;
        const upTile = new THREE.Mesh(tileGeo, mats.ceramicLiner);
        upTile.position.set(tx, 0.21, 0.58);
        upTile.rotation.x = -0.08;
        const dnTile = new THREE.Mesh(tileGeo, mats.ceramicLiner);
        dnTile.position.set(tx, -0.21, 0.58);
        dnTile.rotation.x = 0.08;
        kit.add(upTile, dnTile);
      }

      const cylGeo = new THREE.CylinderGeometry(0.025, 0.029, 0.68, 16);
      cylGeo.rotateX(Math.PI * 0.5);
      for (const sx of [-0.46, 0.46]) {
        for (const sy of [-0.30, 0.30]) {
          const act = new THREE.Mesh(cylGeo, mats.heatTitanium);
          act.position.set(sx, sy, 0.38);
          kit.add(act);
        }
      }

      // Segmented rectangular afterburner flameholder bars
      const fh = tagSubassembly(new THREE.Group(), `sub_f22_flameholder_${tag}`);
      for (const fy of [-0.10, 0.0, 0.10]) {
        const bar = new THREE.Mesh(new THREE.BoxGeometry(0.84, 0.024, 0.04), mats.flameGlow);
        bar.position.set(0, fy, 0.28);
        fh.add(bar);
      }
      kit.add(fh);

      piv.add(kit);
      attachedNozzles.push({ parent: piv, child: kit });
    }

    for (const side of [-1, 1]) {
      const tag = side < 0 ? 'port' : 'stbd';
      const fan = buildCompressorFan(0.36, mats, 24, `f22_f119_${tag}`);
      fan.group.position.set(side * 1.46, -0.06, -3.44);
      root.add(fan.group);
      spinningFans.push(fan.rotor);

      const vaneGrp = tagSubassembly(new THREE.Group(), `sub_f22_caret_vanes_${tag}`);
      const vaneGeo = new THREE.BoxGeometry(0.022, 0.62, 0.24);
      for (let v = -1; v <= 1; v++) {
        const vane = new THREE.Mesh(vaneGeo, mats.darkMetal);
        vane.position.set(side * 1.46 + v * 0.14, -0.06, -3.50);
        vane.rotation.z = side * 0.24;
        vaneGrp.add(vane);
      }
      root.add(vaneGrp);
    }

    return { root, attached: attachedNozzles };
  }

  if (id === 'f35') {
    const noz = buildMultiPetalNozzle(0.75, 0.66, 1.46, 20, mats, 'f35_f135');
    noz.position.set(0, 0.0, 6.22);
    root.add(noz);

    for (const side of [-1, 1]) {
      const tag = side < 0 ? 'port' : 'stbd';
      const fan = buildCompressorFan(0.30, mats, 24, `f35_dsi_${tag}`);
      fan.group.position.set(side * 1.24, -0.04, -3.18);
      root.add(fan.group);
      spinningFans.push(fan.rotor);

      const vaneGrp = tagSubassembly(new THREE.Group(), `sub_f35_dsi_vanes_${tag}`);
      for (let v = -1; v <= 1; v++) {
        const vane = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.48, 0.18), mats.darkMetal);
        vane.position.set(side * 1.24 + v * 0.11, -0.04, -3.22);
        vaneGrp.add(vane);
      }
      root.add(vaneGrp);
    }
    return { root, attached: [] };
  }

  if (id === 'b2') {
    for (const side of [-1, 1]) {
      const nx = side * 4.35;
      const tag = side < 0 ? 'port' : 'stbd';

      const sduct = tagSubassembly(new THREE.Group(), `sub_b2_sduct_inlet_${tag}`);
      for (let v = -1; v <= 1; v++) {
        const vane = new THREE.Mesh(new THREE.BoxGeometry(0.055, 0.54, 0.65), mats.darkMetal);
        vane.position.set(nx + v * 0.42, 1.38, -3.02);
        vane.rotation.y = side * 0.32;
        sduct.add(vane);
      }
      for (let d = 0; d < 2; d++) {
        const auxDoor = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.04, 0.48), mats.titanium);
        auxDoor.position.set(nx + (d === 0 ? -0.36 : 0.36), 1.88, -1.65);
        auxDoor.rotation.x = -0.14;
        sduct.add(auxDoor);
      }
      root.add(sduct);

      const fan = buildCompressorFan(0.36, mats, 24, `b2_f118_${tag}`);
      fan.group.position.set(nx, 1.38, -2.92);
      fan.group.rotation.y = side * 0.30;
      root.add(fan.group);
      spinningFans.push(fan.rotor);

      // 16-tile ceramic/carbon over-wing exhaust trough + mixing chevrons
      const trough = tagSubassembly(new THREE.Group(), `sub_b2_exhaust_trough_${tag}`);
      const tileGeo = new THREE.BoxGeometry(0.35, 0.042, 0.48);
      for (let row = 0; row < 4; row++) {
        for (let col = 0; col < 4; col++) {
          const tile = new THREE.Mesh(tileGeo, ((row + col) & 1) ? mats.ceramicLiner : mats.darkMetal);
          tile.position.set(nx + (col - 1.5) * 0.38, 1.24 - row * 0.055, 4.18 + row * 0.52);
          tile.rotation.x = 0.12;
          trough.add(tile);
        }
      }
      for (let c = -2; c <= 2; c++) {
        const chev = new THREE.Mesh(new THREE.ConeGeometry(0.14, 0.36, 16), mats.heatTitanium);
        chev.rotation.x = Math.PI * 0.5;
        chev.scale.set(1.0, 0.25, 1.0);
        chev.position.set(nx + c * 0.28, 1.34, 4.10);
        trough.add(chev);
      }
      root.add(trough);
    }
    return { root, attached: [] };
  }

  // F-14D Super Tomcat
  for (const side of [-1, 1]) {
    const nx = side * 1.24;
    const tag = side < 0 ? 'port' : 'stbd';

    const noz = buildMultiPetalNozzle(0.62, 0.52, 1.10, 20, mats, `f14_f110_${tag}`);
    noz.position.set(nx, -0.14, 8.41);
    root.add(noz);

    const fan = buildCompressorFan(0.36, mats, 24, `f14_f110_${tag}`);
    fan.group.position.set(side * 1.38, -0.18, -2.84);
    root.add(fan.group);
    spinningFans.push(fan.rotor);

    const rampGrp = tagSubassembly(new THREE.Group(), `sub_f14_intake_ramps_${tag}`);
    for (let r = 0; r < 3; r++) {
      const ramp = new THREE.Mesh(new THREE.BoxGeometry(0.88, 0.04, 0.42), mats.titanium);
      ramp.position.set(side * 1.38, 0.16 - r * 0.05, -2.86 + r * 0.38);
      ramp.rotation.x = 0.14 + r * 0.05;
      rampGrp.add(ramp);
    }
    root.add(rampGrp);
  }
  return { root, attached: [] };
}

// ---------------------------------------------------------------------------
// Pass 4A: Hard-Surface Structural Sub-Assemblies, Ordnance & Aviation Lights
// ---------------------------------------------------------------------------

function buildFlapCanoe(length, radius, mats, name) {
  const g = tagSubassembly(new THREE.Group(), name);
  const body = new THREE.Mesh(new THREE.CylinderGeometry(radius * 0.55, radius, length * 0.65, 20), mats.titanium);
  body.rotation.x = Math.PI * 0.5;
  const nose = new THREE.Mesh(new THREE.SphereGeometry(radius * 0.55, 20, 16), mats.titanium);
  nose.position.z = -length * 0.325;
  const tail = new THREE.Mesh(new THREE.ConeGeometry(radius, length * 0.42, 20), mats.darkMetal);
  tail.rotation.x = Math.PI * 0.5;
  tail.position.z = length * 0.535;
  g.add(body, nose, tail);
  return g;
}

function buildHingeActuator(length, mats, name) {
  const g = tagSubassembly(new THREE.Group(), name);
  const housing = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.055, length), mats.darkMetal);
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.014, 0.014, length * 1.25, 16), mats.titanium);
  rod.rotation.x = Math.PI * 0.5;
  g.add(housing, rod);
  return g;
}

function buildRefuelingSlipway(mats, scale = 1.0) {
  const g = tagSubassembly(new THREE.Group(), 'sub_uarrsi_refueling_slipway');
  const frame = new THREE.Mesh(new THREE.BoxGeometry(0.54 * scale, 0.042 * scale, 1.16 * scale), mats.darkMetal);
  const recess = new THREE.Mesh(new THREE.BoxGeometry(0.36 * scale, 0.050 * scale, 0.86 * scale), mats.ceramicLiner);
  recess.position.y = -0.005 * scale;
  const portRing = new THREE.Mesh(new THREE.TorusGeometry(0.105 * scale, 0.018 * scale, 16, 24), mats.titanium);
  portRing.rotation.x = Math.PI * 0.5;
  portRing.position.set(0, 0.022 * scale, 0.14 * scale);

  for (const side of [-1, 1]) {
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.030 * scale, 0.018 * scale, 0.82 * scale), mats.refuelGlow);
    strip.position.set(side * 0.21 * scale, 0.020 * scale, 0);
    g.add(strip);
  }
  g.add(frame, recess, portRing);
  return g;
}

function buildBladeAntenna(height, chord, mats, name) {
  const g = tagSubassembly(new THREE.Group(), name);
  const base = new THREE.Mesh(new THREE.CylinderGeometry(chord * 0.26, chord * 0.34, 0.024, 16), mats.darkMetal);
  const blade = new THREE.Mesh(new THREE.BoxGeometry(0.022, height, chord), mats.titanium);
  blade.position.set(0, height * 0.48, height * 0.22);
  blade.rotation.x = -0.34;
  g.add(base, blade);
  return g;
}

function buildPitotAndAoASuite(mats, side, name) {
  const g = tagSubassembly(new THREE.Group(), name);
  const mount = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.030, 0.09, 16), mats.darkMetal);
  mount.rotation.z = Math.PI * 0.5;
  const probe = new THREE.Mesh(new THREE.CylinderGeometry(0.006, 0.013, 0.44, 16), mats.titanium);
  probe.rotation.x = Math.PI * 0.5;
  probe.position.set(side * 0.055, 0, -0.21);

  const aoaVane = new THREE.Mesh(new THREE.BoxGeometry(0.085, 0.012, 0.062), mats.titanium);
  aoaVane.position.set(side * 0.052, -0.055, 0.12);
  g.add(mount, probe, aoaVane);
  return g;
}

function buildAIM9XMissile(mats, name = 'sub_ordnance_aim9x') {
  const g = tagSubassembly(new THREE.Group(), name);
  const len = 2.68;
  const rad = 0.064;

  const body = new THREE.Mesh(new THREE.CylinderGeometry(rad, rad, len, 24), mats.missileBody);
  body.rotation.x = Math.PI * 0.5;
  g.add(body);

  const seeker = new THREE.Mesh(new THREE.SphereGeometry(rad * 0.98, 24, 16), mats.sapphireLens);
  seeker.position.z = -len * 0.5;
  g.add(seeker);

  const band = new THREE.Mesh(new THREE.CylinderGeometry(rad * 1.02, rad * 1.02, 0.10, 24), mats.pullHandleYellow);
  band.rotation.x = Math.PI * 0.5;
  band.position.z = -len * 0.28;
  g.add(band);

  const fwdFinGeo = new THREE.BoxGeometry(0.012, 0.18, 0.24);
  const aftFinGeo = new THREE.BoxGeometry(0.014, 0.24, 0.34);
  for (let i = 0; i < 4; i++) {
    const ang = Math.PI * 0.25 + i * Math.PI * 0.5;
    const fH = new THREE.Group();
    fH.rotation.z = ang;
    const ff = new THREE.Mesh(fwdFinGeo, mats.missileDark);
    ff.position.set(0, rad + 0.075, -len * 0.36);
    const af = new THREE.Mesh(aftFinGeo, mats.missileDark);
    af.position.set(0, rad + 0.105, len * 0.42);
    fH.add(ff, af);
    g.add(fH);
  }

  const noz = new THREE.Mesh(new THREE.CylinderGeometry(rad * 0.65, rad * 0.88, 0.14, 20), mats.darkMetal);
  noz.rotation.x = Math.PI * 0.5;
  noz.position.z = len * 0.5 + 0.05;
  g.add(noz);

  return g;
}

function buildAIM120Missile(mats, name = 'sub_ordnance_aim120') {
  const g = tagSubassembly(new THREE.Group(), name);
  const len = 3.15;
  const rad = 0.086;

  const body = new THREE.Mesh(new THREE.CylinderGeometry(rad, rad, len * 0.84, 24), mats.missileBody);
  body.rotation.x = Math.PI * 0.5;
  body.position.z = len * 0.08;
  g.add(body);

  const cone = new THREE.Mesh(new THREE.ConeGeometry(rad, len * 0.26, 24), mats.missileBody);
  cone.rotation.x = -Math.PI * 0.5;
  cone.position.z = -len * 0.47;
  g.add(cone);

  const band = new THREE.Mesh(new THREE.CylinderGeometry(rad * 1.02, rad * 1.02, 0.11, 24), mats.pullHandleYellow);
  band.rotation.x = Math.PI * 0.5;
  band.position.z = -len * 0.18;
  g.add(band);

  const midFinGeo = new THREE.BoxGeometry(0.015, 0.28, 0.44);
  const aftFinGeo = new THREE.BoxGeometry(0.014, 0.26, 0.32);
  for (let i = 0; i < 4; i++) {
    const ang = Math.PI * 0.25 + i * Math.PI * 0.5;
    const h = new THREE.Group();
    h.rotation.z = ang;
    const mf = new THREE.Mesh(midFinGeo, mats.missileDark);
    mf.position.set(0, rad + 0.12, 0.04);
    const af = new THREE.Mesh(aftFinGeo, mats.missileDark);
    af.position.set(0, rad + 0.11, len * 0.41);
    h.add(mf, af);
    g.add(h);
  }

  return g;
}

function buildPylonAndRail(mats, height, length, name) {
  const g = tagSubassembly(new THREE.Group(), name);
  const pylon = new THREE.Mesh(new THREE.BoxGeometry(0.085, height, length * 0.72), mats.titanium);
  const rail = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.065, length), mats.darkMetal);
  rail.position.y = -height * 0.5;
  g.add(pylon, rail);
  return g;
}

function buildNavLightBezel(mat, mats, name) {
  const g = tagSubassembly(new THREE.Group(), name);
  const housing = new THREE.Mesh(new THREE.CylinderGeometry(0.036, 0.044, 0.10, 16), mats.darkMetal);
  housing.rotation.x = Math.PI * 0.5;
  const lens = new THREE.Mesh(new THREE.SphereGeometry(0.038, 20, 16), mat);
  lens.position.z = -0.04;
  g.add(housing, lens);
  return g;
}

function buildHardwareOrdnanceAndLights(id, mats, kinematicRefs, strobes, showOrdnance) {
  const hwGroup = tagSubassembly(new THREE.Group(), `sub_hardware_suite_${id}`);
  const ordGroup = tagSubassembly(new THREE.Group(), `sub_ordnance_suite_${id}`);
  const lightGroup = tagSubassembly(new THREE.Group(), `sub_lighting_rig_${id}`);
  const attached = [];

  const addStrobe = (x, y, z, name, parent = lightGroup) => {
    const sg = tagSubassembly(new THREE.Group(), name);
    const base = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.054, 0.028, 16), mats.darkMetal);
    const dome = new THREE.Mesh(new THREE.SphereGeometry(0.040, 20, 16), mats.strobeWhite.clone());
    dome.position.y = 0.020;
    sg.add(base, dome);
    sg.position.set(x, y, z);
    parent.add(sg);
    strobes.push(dome.material);
  };

  const addSlimeStrip = (x, y, z, w, h, l, rotY, rotZ, name, parent = lightGroup) => {
    const frame = tagSubassembly(new THREE.Group(), name);
    const bezel = new THREE.Mesh(new THREE.BoxGeometry(w + 0.014, h + 0.014, l + 0.02), mats.darkMetal);
    const strip = new THREE.Mesh(new THREE.BoxGeometry(w, h, l), mats.slimeLight);
    strip.position.x = w < l ? (x >= 0 ? 0.008 : -0.008) : 0;
    frame.add(bezel, strip);
    frame.position.set(x, y, z);
    frame.rotation.set(0, rotY, rotZ);
    parent.add(frame);
  };

  if (id === 'sr71') {
    const starTracker = tagSubassembly(new THREE.Group(), 'sub_sr71_astro_star_tracker');
    const bezel = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 0.08, 24), mats.darkMetal);
    const lens = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.09, 24), mats.sapphireLens);
    starTracker.add(bezel, lens);
    starTracker.position.set(0, 0.99, -5.65);
    hwGroup.add(starTracker);

    const refuel = buildRefuelingSlipway(mats, 1.15);
    refuel.position.set(0, 0.96, -2.55);
    hwGroup.add(refuel);

    for (const side of [-1, 1]) {
      const tag = side < 0 ? 'port' : 'stbd';
      for (let k = 0; k < 6; k++) {
        const strap = new THREE.Mesh(new THREE.BoxGeometry(0.30, 0.028, 0.14), mats.heatTitanium);
        strap.position.set(side * (1.15 + k * 0.08), -0.08, -10.5 + k * 2.2);
        hwGroup.add(tagSubassembly(strap, `sub_sr71_chine_strap_${tag}_${k}`));
      }
      const camWin = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.04, 0.72), mats.sapphireLens);
      camWin.position.set(side * 0.42, -0.62, -9.8);
      hwGroup.add(tagSubassembly(camWin, `sub_sr71_recon_camera_${tag}`));

      const probes = buildPitotAndAoASuite(mats, side, `sub_sr71_probes_${tag}`);
      probes.position.set(side * 0.56, -0.06, -13.15);
      hwGroup.add(probes);

      for (let c = 0; c < 3; c++) {
        const canoe = buildFlapCanoe(1.25, 0.085, mats, `sub_sr71_elevon_canoe_${tag}_${c}`);
        canoe.position.set(side * (5.35 + c * 1.15), -0.14, 12.65);
        hwGroup.add(canoe);
      }
      for (let h = 0; h < 2; h++) {
        const hinge = buildHingeActuator(0.55, mats, `sub_sr71_rudder_hinge_${tag}_${h}`);
        hinge.position.set(side * 4.28, 1.4 + h * 1.6, 12.45);
        hwGroup.add(hinge);
      }

      const nav = buildNavLightBezel(side < 0 ? mats.navRed : mats.navGreen, mats, `sub_sr71_nav_${tag}`);
      nav.position.set(side * 8.40, 0.04, 11.95);
      lightGroup.add(nav);

      addSlimeStrip(side * 1.48, 0.18, -7.8, 0.025, 0.07, 0.72, 0, 0, `sub_sr71_slime_fwd_${tag}`);
      addSlimeStrip(side * 4.48, 2.35, 11.4, 0.025, 0.07, 0.78, 0, side * 0.26, `sub_sr71_slime_tail_${tag}`);
    }

    const ant1 = buildBladeAntenna(0.30, 0.26, mats, 'sub_sr71_uhf_dorsal');
    ant1.position.set(0, 0.96, 1.4);
    const ant2 = buildBladeAntenna(0.22, 0.22, mats, 'sub_sr71_iff_ventral');
    ant2.rotation.z = Math.PI;
    ant2.position.set(0, -0.62, 4.2);
    hwGroup.add(ant1, ant2);

    addStrobe(0, 0.99, 4.8, 'sub_sr71_strobe_dorsal');
    addStrobe(0, -0.78, -2.2, 'sub_sr71_strobe_ventral');
  } else if (id === 'f22') {
    const refuel = buildRefuelingSlipway(mats, 0.95);
    refuel.position.set(0, 0.95, -0.65);
    hwGroup.add(refuel);

    const gun = tagSubassembly(new THREE.Group(), 'sub_f22_m61a2_gun_port');
    const fairing = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.12, 0.92), mats.darkMetal);
    const muzzle = new THREE.Mesh(new THREE.CylinderGeometry(0.045, 0.045, 0.26, 16), mats.ceramicLiner);
    muzzle.rotation.x = Math.PI * 0.5;
    muzzle.position.z = -0.44;
    gun.add(fairing, muzzle);
    gun.position.set(1.36, 0.44, -2.35);
    hwGroup.add(gun);

    for (const side of [-1, 1]) {
      const tag = side < 0 ? 'port' : 'stbd';
      for (let c = 0; c < 3; c++) {
        const canoe = buildFlapCanoe(1.05, 0.070, mats, `sub_f22_flap_canoe_${tag}_${c}`);
        canoe.position.set(side * (2.65 + c * 1.35), -0.14, 3.72 - c * 0.34);
        hwGroup.add(canoe);
      }
      for (let h = 0; h < 2; h++) {
        const hinge = buildHingeActuator(0.45, mats, `sub_f22_stab_hinge_${tag}_${h}`);
        hinge.position.set(side * (2.2 + h * 1.1), -0.08, 7.65);
        hwGroup.add(hinge);
      }

      const probes = buildPitotAndAoASuite(mats, side, `sub_f22_probes_${tag}`);
      probes.position.set(side * 0.62, -0.05, -7.25);
      hwGroup.add(probes);

      const rwr = new THREE.Mesh(new THREE.SphereGeometry(0.075, 20, 16), mats.sapphireLens);
      rwr.scale.set(0.7, 0.5, 1.8);
      rwr.position.set(side * 1.88, 0.12, -1.65);
      hwGroup.add(tagSubassembly(rwr, `sub_f22_rwr_sensor_${tag}`));

      const louver = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.036, 0.68), mats.darkMetal);
      louver.position.set(side * 0.88, 0.94, 2.1);
      hwGroup.add(tagSubassembly(louver, `sub_f22_ecs_louver_${tag}`));

      const spineFairing = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.06, 1.45), mats.titanium);
      spineFairing.position.set(side * 0.82, 0.92, 4.4);
      hwGroup.add(tagSubassembly(spineFairing, `sub_f22_avionics_spine_${tag}`));

      if (showOrdnance) {
        const pyIn = buildPylonAndRail(mats, 0.24, 2.25, `sub_f22_pylon_in_${tag}`);
        pyIn.position.set(side * 3.05, -0.16, 1.85);
        const amraam = buildAIM120Missile(mats, `sub_f22_aim120_${tag}`);
        amraam.position.set(side * 3.05, -0.35, 1.85);
        ordGroup.add(pyIn, amraam);

        const pyOut = buildPylonAndRail(mats, 0.20, 1.85, `sub_f22_pylon_out_${tag}`);
        pyOut.position.set(side * 4.45, -0.14, 2.35);
        const aim9 = buildAIM9XMissile(mats, `sub_f22_aim9x_${tag}`);
        aim9.position.set(side * 4.45, -0.31, 2.35);
        ordGroup.add(pyOut, aim9);
      }

      const nav = buildNavLightBezel(side < 0 ? mats.navRed : mats.navGreen, mats, `sub_f22_nav_${tag}`);
      nav.position.set(side * 6.72, 0.01, 3.32);
      lightGroup.add(nav);

      addSlimeStrip(side * 1.26, 0.16, -4.4, 0.024, 0.06, 0.58, 0, 0, `sub_f22_slime_fwd_${tag}`);
      addSlimeStrip(side * 2.48, 2.15, 6.4, 0.024, 0.06, 0.64, 0, -side * 0.48, `sub_f22_slime_tail_${tag}`);
    }

    const antDorsal = buildBladeAntenna(0.22, 0.20, mats, 'sub_f22_iff_antenna');
    antDorsal.position.set(0, 0.95, 3.6);
    const antVentral = buildBladeAntenna(0.18, 0.18, mats, 'sub_f22_uhf_ventral');
    antVentral.rotation.z = Math.PI;
    antVentral.position.set(0, -0.78, 5.2);
    hwGroup.add(antDorsal, antVentral);

    addStrobe(0, 0.97, 1.4, 'sub_f22_strobe_dorsal');
    addStrobe(0, -0.96, 0.6, 'sub_f22_strobe_ventral');
  } else if (id === 'f35') {
    const refuel = buildRefuelingSlipway(mats, 0.86);
    refuel.position.set(0, 1.03, -0.55);
    hwGroup.add(refuel);

    const gunBlister = tagSubassembly(new THREE.Group(), 'sub_f35_gau22_cannon_fairing');
    const pod = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.14, 1.35, 20), mats.darkMetal);
    pod.rotation.x = Math.PI * 0.5;
    const port = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 0.16, 16), mats.ceramicLiner);
    port.rotation.x = Math.PI * 0.5;
    port.position.z = -0.68;
    gunBlister.add(pod, port);
    gunBlister.position.set(-0.84, 0.68, -1.65);
    hwGroup.add(gunBlister);

    const eotsFrame = new THREE.Mesh(new THREE.TorusGeometry(0.24, 0.025, 16, 24), mats.titanium);
    eotsFrame.scale.set(1.0, 0.72, 1.0);
    eotsFrame.position.set(0, -0.58, -5.58);
    hwGroup.add(tagSubassembly(eotsFrame, 'sub_f35_eots_bezel'));

    const dasCoords = [[0, 0.74, -5.15], [0, -0.78, -3.95], [-1.05, 0.55, 1.2], [1.05, 0.55, 1.2]];
    dasCoords.forEach(([dx, dy, dz], idx) => {
      const das = new THREE.Mesh(new THREE.SphereGeometry(0.055, 20, 16), mats.sapphireLens);
      das.position.set(dx, dy, dz);
      hwGroup.add(tagSubassembly(das, `sub_f35_das_sensor_${idx}`));
    });

    for (const side of [-1, 1]) {
      const tag = side < 0 ? 'port' : 'stbd';
      for (let c = 0; c < 3; c++) {
        const canoe = buildFlapCanoe(0.92, 0.064, mats, `sub_f35_flap_canoe_${tag}_${c}`);
        canoe.position.set(side * (2.15 + c * 1.15), -0.11, 3.05 - c * 0.18);
        hwGroup.add(canoe);
      }
      for (let h = 0; h < 2; h++) {
        const hinge = buildHingeActuator(0.42, mats, `sub_f35_stab_hinge_${tag}_${h}`);
        hinge.position.set(side * (1.8 + h * 0.8), -0.06, 6.25);
        hwGroup.add(hinge);
      }

      const probes = buildPitotAndAoASuite(mats, side, `sub_f35_probes_${tag}`);
      probes.position.set(side * 0.54, -0.02, -5.85);
      hwGroup.add(probes);

      const ecs = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.04, 0.65), mats.darkMetal);
      ecs.position.set(side * 0.76, 0.98, 2.2);
      hwGroup.add(tagSubassembly(ecs, `sub_f35_ecs_exhaust_${tag}`));

      if (showOrdnance) {
        const pyIn = buildPylonAndRail(mats, 0.22, 2.15, `sub_f35_pylon_in_${tag}`);
        pyIn.position.set(side * 2.55, -0.14, 1.65);
        const amraam = buildAIM120Missile(mats, `sub_f35_aim120_${tag}`);
        amraam.position.set(side * 2.55, -0.34, 1.65);
        ordGroup.add(pyIn, amraam);

        const pyOut = buildPylonAndRail(mats, 0.18, 1.75, `sub_f35_pylon_out_${tag}`);
        pyOut.position.set(side * 3.85, -0.12, 2.15);
        const aim9 = buildAIM9XMissile(mats, `sub_f35_aim9x_${tag}`);
        aim9.position.set(side * 3.85, -0.29, 2.15);
        ordGroup.add(pyOut, aim9);
      }

      const nav = buildNavLightBezel(side < 0 ? mats.navRed : mats.navGreen, mats, `sub_f35_nav_${tag}`);
      nav.position.set(side * 5.28, 0.02, 2.30);
      lightGroup.add(nav);

      addSlimeStrip(side * 1.16, 0.24, -3.5, 0.022, 0.055, 0.54, 0, 0, `sub_f35_slime_fwd_${tag}`);
      addSlimeStrip(side * 1.88, 1.85, 5.2, 0.022, 0.055, 0.58, 0, -side * 0.44, `sub_f35_slime_tail_${tag}`);
    }

    const iff = buildBladeAntenna(0.18, 0.18, mats, 'sub_f35_iff_dorsal');
    iff.position.set(0, 1.02, 2.8);
    hwGroup.add(iff);

    addStrobe(0, 1.04, 1.8, 'sub_f35_strobe_dorsal');
    addStrobe(0, -0.96, 0.4, 'sub_f35_strobe_ventral');
  } else if (id === 'b2') {
    const refuel = buildRefuelingSlipway(mats, 1.35);
    refuel.position.set(0, 3.22, -1.25);
    hwGroup.add(refuel);

    for (let h = 0; h < 4; h++) {
      const hatch = new THREE.Mesh(new THREE.BoxGeometry(1.45 - h * 0.18, 0.055, 1.10), mats.darkMetal);
      hatch.position.set(0, 2.72 - h * 0.48, 1.65 + h * 1.80);
      hatch.rotation.x = 0.22;
      hwGroup.add(tagSubassembly(hatch, `sub_b2_dorsal_hatch_${h}`));
    }

    for (const side of [-1, 1]) {
      const tag = side < 0 ? 'port' : 'stbd';
      for (let p = 0; p < 6; p++) {
        const ads = new THREE.Mesh(new THREE.CylinderGeometry(0.10, 0.12, 0.032, 20), mats.titanium);
        ads.position.set(side * (1.2 + p * 0.82), 0.72 - p * 0.07, -9.25 + p * 0.62);
        ads.rotation.x = -0.35;
        hwGroup.add(tagSubassembly(ads, `sub_b2_ads_port_${tag}_${p}`));
      }

      const actSpots = [[7.4, 6.4], [11.2, 8.2], [14.8, 8.6], [19.6, 6.8], [22.8, 8.2]];
      actSpots.forEach(([ax, az], idx) => {
        const canoe = buildFlapCanoe(1.40, 0.090, mats, `sub_b2_actuator_canoe_${tag}_${idx}`);
        canoe.position.set(side * ax, -0.22, az);
        hwGroup.add(canoe);
      });

      for (let r = 0; r < 2; r++) {
        const hinge = buildHingeActuator(0.68, mats, `sub_b2_rudder_hinge_${tag}_${r}`);
        hinge.position.set(side * (21.6 + r * 2.1), -0.14, 8.15);
        hwGroup.add(hinge);
      }

      const nav = buildNavLightBezel(side < 0 ? mats.navRed : mats.navGreen, mats, `sub_b2_nav_${tag}`);
      nav.position.set(side * 26.08, -0.06, 9.45);
      lightGroup.add(nav);

      addSlimeStrip(side * 2.45, 2.45, -4.6, 0.04, 0.07, 1.15, 0, 0, `sub_b2_slime_dome_${tag}`);
      addSlimeStrip(side * 16.5, 0.36, 4.2, 0.04, 0.05, 1.35, -side * 0.58, 0, `sub_b2_slime_wing_${tag}`);
    }

    const baySpine = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.06, 8.8), mats.darkMetal);
    baySpine.position.set(0, -1.60, 0.2);
    hwGroup.add(tagSubassembly(baySpine, 'sub_b2_weapons_bay_spine'));

    addStrobe(0, 3.28, -3.4, 'sub_b2_strobe_dorsal');
    addStrobe(0, -1.58, -3.2, 'sub_b2_strobe_ventral');
  } else {
    // F-14D Super Tomcat
    const tcsPod = tagSubassembly(new THREE.Group(), 'sub_f14_chin_tcs_irst_pod');
    const podBody = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.16, 1.35, 24), mats.darkMetal);
    podBody.rotation.x = Math.PI * 0.5;
    const tcsLens = new THREE.Mesh(new THREE.SphereGeometry(0.085, 20, 16), mats.sapphireLens);
    tcsLens.position.set(-0.07, -0.02, -0.68);
    const irstLens = new THREE.Mesh(new THREE.SphereGeometry(0.085, 20, 16), mats.sapphireLens);
    irstLens.position.set(0.07, -0.02, -0.68);
    tcsPod.add(podBody, tcsLens, irstLens);
    tcsPod.position.set(0, -0.56, -6.72);
    hwGroup.add(tcsPod);

    const gun = tagSubassembly(new THREE.Group(), 'sub_f14_m61a1_vulcan');
    const barrel = new THREE.Mesh(new THREE.CylinderGeometry(0.048, 0.056, 0.65, 16), mats.darkMetal);
    barrel.rotation.x = Math.PI * 0.5;
    gun.add(barrel);
    gun.position.set(-0.76, -0.04, -6.15);
    hwGroup.add(gun);

    const refuelDoor = new THREE.Mesh(new THREE.BoxGeometry(0.10, 0.14, 0.92), mats.titanium);
    refuelDoor.position.set(0.66, 0.24, -6.25);
    hwGroup.add(tagSubassembly(refuelDoor, 'sub_f14_refueling_probe_door'));

    const hookGrp = tagSubassembly(new THREE.Group(), 'sub_f14_carrier_arrestor_tailhook');
    const shank = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.052, 2.35, 20), mats.titanium);
    shank.rotation.x = Math.PI * 0.5 + 0.06;
    shank.position.set(0, -0.48, 7.35);
    const shoe = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.038, 16, 24, Math.PI * 1.25), mats.darkMetal);
    shoe.rotation.y = Math.PI * 0.5;
    shoe.position.set(0, -0.58, 8.54);
    const damper = new THREE.Mesh(new THREE.CylinderGeometry(0.028, 0.032, 0.55, 16), mats.heatTitanium);
    damper.position.set(0, -0.32, 6.85);
    damper.rotation.x = -0.35;
    hookGrp.add(shank, shoe, damper);
    hwGroup.add(hookGrp);

    const uhf = buildBladeAntenna(0.26, 0.22, mats, 'sub_f14_uhf_antenna');
    uhf.position.set(0, 0.82, -0.8);
    const tacan = buildBladeAntenna(0.22, 0.20, mats, 'sub_f14_tacan_antenna');
    tacan.position.set(0, 0.80, 3.6);
    const iff = buildBladeAntenna(0.18, 0.18, mats, 'sub_f14_iff_ventral');
    iff.rotation.z = Math.PI;
    iff.position.set(0, -0.56, -4.4);
    hwGroup.add(uhf, tacan, iff);

    for (const side of [-1, 1]) {
      const tag = side < 0 ? 'port' : 'stbd';
      const probes = buildPitotAndAoASuite(mats, side, `sub_f14_probes_${tag}`);
      probes.position.set(side * 0.62, 0.02, -7.25);
      hwGroup.add(probes);

      const seal = new THREE.Mesh(new THREE.BoxGeometry(0.65, 0.14, 2.45), mats.ceramicLiner);
      seal.position.set(side * 2.08, 0.30, 1.35);
      hwGroup.add(tagSubassembly(seal, `sub_f14_wing_glove_seal_${tag}`));

      for (let h = 0; h < 2; h++) {
        const hinge = buildHingeActuator(0.46, mats, `sub_f14_stab_hinge_${tag}_${h}`);
        hinge.position.set(side * (2.4 + h * 1.1), -0.06, 7.65);
        hwGroup.add(hinge);
      }

      if (showOrdnance) {
        const glovePy = buildPylonAndRail(mats, 0.34, 2.25, `sub_f14_glove_pylon_${tag}`);
        glovePy.position.set(side * 2.18, -0.10, -0.15);
        const aim120 = buildAIM120Missile(mats, `sub_f14_aim120_glove_${tag}`);
        aim120.position.set(side * 2.18, -0.36, -0.05);
        const sideRail = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.07, 1.65), mats.darkMetal);
        sideRail.position.set(side * 2.34, -0.12, -0.15);
        const aim9 = buildAIM9XMissile(mats, `sub_f14_aim9x_glove_${tag}`);
        aim9.position.set(side * 2.46, -0.12, -0.18);
        ordGroup.add(glovePy, aim120, tagSubassembly(sideRail, `sub_f14_aim9_rail_${tag}`), aim9);

        const pallet = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.14, 2.55), mats.titanium);
        pallet.position.set(side * 0.48, -0.54, 0.65);
        const tunnelMs = buildAIM120Missile(mats, `sub_f14_tunnel_missile_${tag}`);
        tunnelMs.position.set(side * 0.48, -0.71, 0.68);
        ordGroup.add(tagSubassembly(pallet, `sub_f14_tunnel_pallet_${tag}`), tunnelMs);
      }

      addSlimeStrip(side * 0.98, 0.24, -4.6, 0.024, 0.06, 0.62, 0, 0, `sub_f14_slime_fwd_${tag}`);
      addSlimeStrip(side * 1.54, 1.95, 6.4, 0.024, 0.06, 0.68, 0, -side * 0.09, `sub_f14_slime_tail_${tag}`);
    }

    for (const sp of kinematicRefs.f14SwingPivots) {
      const side = sp.position.x >= 0 ? 1 : -1;
      const tag = side < 0 ? 'port' : 'stbd';
      const wingKit = tagSubassembly(new THREE.Group(), `sub_f14_swingwing_kit_${tag}`);

      for (let c = 0; c < 3; c++) {
        const canoe = buildFlapCanoe(0.76, 0.052, mats, `sub_f14_wing_canoe_${tag}_${c}`);
        canoe.position.set(side * (1.85 + c * 1.75), -0.11, 0.92 - c * 0.22);
        wingKit.add(canoe);
      }
      const nav = buildNavLightBezel(side < 0 ? mats.navRed : mats.navGreen, mats, `sub_f14_nav_${tag}`);
      nav.position.set(side * 7.40, -0.05, -0.05);
      wingKit.add(nav);

      sp.add(wingKit);
      attached.push({ parent: sp, child: wingKit });
    }

    addStrobe(0, 0.84, 1.4, 'sub_f14_strobe_dorsal');
    addStrobe(0, -0.58, -3.4, 'sub_f14_strobe_ventral');
  }

  return { hwGroup, ordGroup, lightGroup, attached };
}

// ---------------------------------------------------------------------------
// Pass 4B: Real Surface-Sampled Flush 3D Instanced Metallic Rivets (3.5K-5.5K)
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

function buildSurfaceInstancedRivets(airframeGroup, skinMeshes, safeBox, targetCount, mats, id, swingPivots) {
  const rivetGeo = getMicroRivetGeometry();
  const upVec = new THREE.Vector3(0, 1, 0);
  const vA = new THREE.Vector3();
  const vB = new THREE.Vector3();
  const vC = new THREE.Vector3();
  const e1 = new THREE.Vector3();
  const e2 = new THREE.Vector3();
  const nrm = new THREE.Vector3();
  const pt = new THREE.Vector3();
  const q = new THREE.Quaternion();
  const sc = new THREE.Vector3();
  const mat4 = new THREE.Matrix4();
  const col = new THREE.Color();
  const relMat = new THREE.Matrix4();

  airframeGroup.updateMatrixWorld(true);
  const swingSet = new Set(swingPivots || []);

  const staticMeshes = [];
  const swingMeshMap = new Map();
  for (const m of skinMeshes) {
    if (!m.visible || !m.geometry || !m.geometry.attributes.position) continue;
    let ownerSwing = null;
    let p = m.parent;
    while (p && p !== airframeGroup) {
      if (swingSet.has(p)) {
        ownerSwing = p;
        break;
      }
      p = p.parent;
    }
    if (ownerSwing) {
      if (!swingMeshMap.has(ownerSwing)) swingMeshMap.set(ownerSwing, []);
      swingMeshMap.get(ownerSwing).push(m);
    } else {
      staticMeshes.push(m);
    }
  }

  const rng = mulberry32(id === 'sr71' ? 7199 : id === 'f22' ? 2299 : id === 'f35' ? 3599 : id === 'b2' ? 2099 : 1499);
  const rivetScaleBase = id === 'b2' ? 1.25 : id === 'sr71' ? 1.05 : 0.95;

  function sampleBucket(meshes, bucketTarget, parentFrame, applyBoxGuard) {
    if (!meshes.length || bucketTarget <= 0) return null;
    const parentInv = new THREE.Matrix4().copy(parentFrame.matrixWorld).invert();

    // Area-weighted CDF across all triangles -> uniform aerospace density, ZERO tip clumping!
    let totalArea = 0;
    const meshEntries = [];
    for (const m of meshes) {
      const g = m.geometry;
      const pos = g.attributes.position;
      const idx = g.index;
      const tris = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
      if (tris <= 0) continue;
      relMat.multiplyMatrices(parentInv, m.matrixWorld);
      const areas = new Float32Array(tris);
      let mArea = 0;
      for (let t = 0; t < tris; t++) {
        const i0 = idx ? idx.getX(t * 3) : t * 3;
        const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
        const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
        vA.fromBufferAttribute(pos, i0).applyMatrix4(relMat);
        vB.fromBufferAttribute(pos, i1).applyMatrix4(relMat);
        vC.fromBufferAttribute(pos, i2).applyMatrix4(relMat);
        e1.subVectors(vB, vA);
        e2.subVectors(vC, vA);
        const a2 = nrm.crossVectors(e1, e2).length();
        // Skip microscopic sliver triangles right at nose/tail apex cones!
        const wArea = a2 > 0.0025 ? a2 : 0.0;
        areas[t] = wArea;
        mArea += wArea;
      }
      if (mArea > 0) {
        totalArea += mArea;
        meshEntries.push({ mesh: m, pos, idx, tris, areas, mArea });
      }
    }
    if (totalArea <= 0) return null;

    const matrices = [];
    const colors = [];
    const areaStep = totalArea / bucketTarget;
    let nextTargetArea = rng() * areaStep;
    let accumArea = 0;

    for (const entry of meshEntries) {
      relMat.multiplyMatrices(parentInv, entry.mesh.matrixWorld);
      const { pos, idx, tris, areas } = entry;

      for (let t = 0; t < tris && matrices.length < bucketTarget; t++) {
        const a = areas[t];
        if (a <= 0) continue;
        accumArea += a;
        if (accumArea < nextTargetArea) continue;

        const i0 = idx ? idx.getX(t * 3) : t * 3;
        const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
        const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;

        vA.fromBufferAttribute(pos, i0).applyMatrix4(relMat);
        vB.fromBufferAttribute(pos, i1).applyMatrix4(relMat);
        vC.fromBufferAttribute(pos, i2).applyMatrix4(relMat);
        e1.subVectors(vB, vA);
        e2.subVectors(vC, vA);
        nrm.crossVectors(e1, e2).normalize();

        while (accumArea >= nextTargetArea && matrices.length < bucketTarget) {
          // Place flush fasteners neatly along structural triangle edges (authentic rib lines!)
          const edgePick = rng();
          let u, v;
          if (edgePick < 0.72) {
            u = 0.12 + rng() * 0.76;
            v = 0.06 + rng() * 0.10;
          } else {
            u = 0.20 + rng() * 0.55;
            v = 0.20 + rng() * (0.75 - u);
          }
          const w = 1.0 - u - v;
          pt.set(
            vA.x * w + vB.x * u + vC.x * v,
            vA.y * w + vB.y * u + vC.y * v,
            vA.z * w + vB.z * u + vC.z * v
          );

          if (!applyBoxGuard || safeBox.containsPoint(pt)) {
            pt.addScaledVector(nrm, 0.0020);
            q.setFromUnitVectors(upVec, nrm);
            const rSc = rivetScaleBase * (0.85 + rng() * 0.30);
            sc.set(rSc, rSc, rSc);
            mat4.compose(pt, q, sc);
            matrices.push(mat4.clone());

            const tone = 0.84 + rng() * 0.26;
            col.setRGB(tone, tone * 1.01, tone * 1.02);
            colors.push(col.clone());
          }
          nextTargetArea += areaStep;
        }
      }
    }

    if (matrices.length === 0) return null;
    const im = new THREE.InstancedMesh(rivetGeo, mats.rivetMat, matrices.length);
    tagSubassembly(im, `sub_instanced_rivets_${id}_${matrices.length}`);
    im.userData.isInstancedRivets = true;
    im.castShadow = false;
    im.receiveShadow = true;
    for (let i = 0; i < matrices.length; i++) {
      im.setMatrixAt(i, matrices[i]);
      im.setColorAt(i, colors[i]);
    }
    im.instanceMatrix.needsUpdate = true;
    if (im.instanceColor) im.instanceColor.needsUpdate = true;
    return im;
  }

  const staticTarget = swingMeshMap.size > 0 ? Math.round(targetCount * 0.74) : targetCount;
  const staticRivets = sampleBucket(staticMeshes, staticTarget, airframeGroup, true);
  const attached = [];

  if (swingMeshMap.size > 0) {
    const perWingTarget = Math.round((targetCount - staticTarget) / swingMeshMap.size);
    for (const [piv, wingMeshes] of swingMeshMap.entries()) {
      const wingRivets = sampleBucket(wingMeshes, perWingTarget, piv, false);
      if (wingRivets) {
        piv.add(wingRivets);
        attached.push({ parent: piv, child: wingRivets });
      }
    }
  }

  return { staticRivets, attached };
}

// ---------------------------------------------------------------------------
// Mesh Role Discovery & Safe Base Snapshot (100% Idempotent Pass Switching!)
// ---------------------------------------------------------------------------

function computeExactBox3(airframeGroup) {
  airframeGroup.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(airframeGroup.matrixWorld).invert();
  const relMat = new THREE.Matrix4();
  const box = new THREE.Box3();
  const v = new THREE.Vector3();

  airframeGroup.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry || !obj.visible) return;
    if (obj.userData && obj.userData.isInstancedRivets) return;
    const pos = obj.geometry.attributes.position;
    if (!pos) return;
    if (!obj.isInstancedMesh) {
      relMat.multiplyMatrices(invRoot, obj.matrixWorld);
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(relMat);
        box.expandByPoint(v);
      }
    }
  });

  return box;
}

function captureBaseSnapshot(aircraftObj, id) {
  aircraftObj.userData = aircraftObj.userData || {};
  if (aircraftObj.userData._escalatorState) {
    return aircraftObj.userData._escalatorState;
  }

  const airframe = aircraftObj.airframeGroup;
  const baseBox = computeExactBox3(airframe);
  const safeBox = baseBox.clone().expandByScalar(-0.025);

  const skinMeshes = [];
  const canopyMeshes = [];
  const oldCockpitPlaceholders = [];
  const originalRecords = [];
  let envMap = null;

  const kinematicRefs = {
    f14SwingPivots: [],
    f22NozzlePivots: [],
    sr71Spikes: []
  };

  for (const child of airframe.children) {
    if (child.isGroup) {
      if (id === 'f14' && Math.abs(Math.abs(child.position.x) - 2.60) < 0.15 && Math.abs(child.position.z - (-0.25)) < 0.15) {
        kinematicRefs.f14SwingPivots.push(child);
      } else if (id === 'f22' && Math.abs(Math.abs(child.position.x) - 0.78) < 0.15 && Math.abs(child.position.z - 8.20) < 0.15) {
        kinematicRefs.f22NozzlePivots.push(child);
      } else if (id === 'sr71' && Math.abs(Math.abs(child.position.x) - 4.28) < 0.15) {
        for (const sub of child.children) {
          if (sub.isMesh && sub.geometry && sub.geometry.type === 'ConeGeometry') {
            kinematicRefs.sr71Spikes.push(sub);
          }
        }
      }
    }
  }

  airframe.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry || !obj.material) return;
    const mat = obj.material;
    if (!envMap && mat.envMap) envMap = mat.envMap;

    const gType = obj.geometry.type;
    const isSkin = Boolean(mat.map && mat.normalMap && mat.userData && mat.userData.leadrEnabled);
    const isCanopy =
      (id === 'sr71' && gType === 'SphereGeometry' && obj.position.y > 0.8 && obj.position.z < -6.5) ||
      (id === 'f22' && gType === 'SphereGeometry' && obj.position.y > 0.7 && obj.position.z < -2.0) ||
      (id === 'f35' && gType === 'SphereGeometry' && obj.position.y > 0.7 && obj.position.z < -2.0) ||
      (id === 'b2' && gType === 'BoxGeometry' && Math.abs(obj.position.y - 2.32) < 0.15 && obj.position.z < -6.0) ||
      (id === 'f14' && gType === 'SphereGeometry' && obj.position.y > 0.75 && obj.position.z < -2.0);

    const isOldPlaceholderSeat =
      (id === 'f22' && gType === 'CylinderGeometry' && obj.position.y > 0.85 && Math.abs(obj.position.z - (-4.05)) < 0.25) ||
      (id === 'f14' && gType === 'CylinderGeometry' && obj.position.y > 0.85 && obj.position.z < -2.5 && obj.position.z > -5.5);

    const triCount = obj.geometry.index
      ? Math.floor(obj.geometry.index.count / 3)
      : Math.floor(obj.geometry.attributes.position.count / 3);

    const isCurvedMesh = gType !== 'BoxGeometry' && gType !== 'PlaneGeometry' && gType !== 'CircleGeometry';
    const isSubdividable = isSkin && isCurvedMesh && triCount >= 48;

    obj.userData = obj.userData || {};
    obj.userData.isBaseAirframePart = true;

    const rec = {
      mesh: obj,
      origGeo: obj.geometry,
      origMat: obj.material,
      origVisible: obj.visible,
      isSkin,
      isCanopy,
      isOldPlaceholderSeat,
      isSubdividable,
      baseTris: triCount,
      cachedGeoPass3: null,
      cachedGeoPass5: null
    };
    originalRecords.push(rec);

    if (isSkin) skinMeshes.push(obj);
    if (isCanopy) canopyMeshes.push(obj);
    if (isOldPlaceholderSeat) oldCockpitPlaceholders.push(obj);
  });

  const state = {
    id,
    envMap,
    baseBox,
    safeBox,
    originalRecords,
    skinMeshes,
    canopyMeshes,
    oldCockpitPlaceholders,
    kinematicRefs,
    currentPass: 1,
    currentTextureRes: 1024,
    escalatorGroup: null,
    attachedChildren: [],
    spinningFans: [],
    strobeMaterials: [],
    upgradedMaterials: new Map(),
    fxWrapped: false
  };

  if (aircraftObj.controls && typeof aircraftObj.controls.updateFX === 'function') {
    const origUpdateFX = aircraftObj.controls.updateFX.bind(aircraftObj.controls);
    aircraftObj.controls.updateFX = (tSec) => {
      origUpdateFX(tSec);
      const t = Number(tSec) || 0;
      for (const rotor of state.spinningFans) {
        rotor.rotation.z = t * 26.0;
      }
      const phase = t % 1.35;
      const flash = (phase < 0.065) || (phase > 0.16 && phase < 0.225);
      const emissivePower = flash ? 4.8 : 0.22;
      for (const sm of state.strobeMaterials) {
        sm.emissiveIntensity = emissivePower;
      }
    };
    state.fxWrapped = true;
  }

  aircraftObj.userData._escalatorState = state;
  return state;
}

function clearDynamicDetails(state, airframe) {
  if (state.escalatorGroup) {
    airframe.remove(state.escalatorGroup);
    state.escalatorGroup = null;
  }
  for (const { parent, child } of state.attachedChildren) {
    if (parent && child) parent.remove(child);
  }
  state.attachedChildren = [];
  state.spinningFans = [];
  state.strobeMaterials = [];
}

function getUpgradedSkinMaterial(state, origMat, pbrBundle, useMicroDetail) {
  const key = `${origMat.uuid}:${pbrBundle.metadata.resolution}:${useMicroDetail ? 1 : 0}`;
  if (state.upgradedMaterials.has(key)) {
    return state.upgradedMaterials.get(key);
  }

  const spec = pbrBundle.metadata.spec || AIRCRAFT_FINISH_SPECS[state.id] || AIRCRAFT_FINISH_SPECS.f14;
  const origLum = origMat.color ? (0.299 * origMat.color.r + 0.587 * origMat.color.g + 0.114 * origMat.color.b) : 1.0;
  const isTrim = origLum < 0.72;
  const tintHex = isTrim ? 0xd2d8e2 : 0xffffff;

  const mat = new THREE.MeshPhysicalMaterial({
    color: tintHex,
    map: pbrBundle.map,
    normalMap: pbrBundle.normalMap,
    normalScale: new THREE.Vector2(spec.normalScale, spec.normalScale),
    roughnessMap: pbrBundle.roughnessMap,
    metalnessMap: pbrBundle.metalnessMap,
    aoMap: pbrBundle.aoMap,
    aoMapIntensity: spec.aoIntensity,
    metalness: spec.baseMetalness,
    roughness: spec.baseRoughness,
    clearcoat: spec.clearcoat,
    clearcoatRoughness: spec.clearcoatRoughness,
    envMap: origMat.envMap || state.envMap || null,
    envMapIntensity: spec.envMapIntensity,
    side: origMat.side
  });

  if (useMicroDetail) {
    injectUltraDetailAndLEADR(mat, pbrBundle.detailNormalMap, {
      detailRepeat: spec.detailRepeat,
      detailStrength: spec.detailStrength,
      leadrKappa: 0.72
    });
  } else {
    injectUltraDetailAndLEADR(mat, pbrBundle.detailNormalMap, {
      detailRepeat: spec.detailRepeat,
      detailStrength: 0.0,
      leadrKappa: 0.68
    });
    mat.userData.ultraDetailEnabled = false;
  }

  state.upgradedMaterials.set(key, mat);
  return mat;
}

// ---------------------------------------------------------------------------
// Public API: escalateAircraftDetail(aircraftObj, aircraftId, targetPass, options)
// ---------------------------------------------------------------------------

export function escalateAircraftDetail(aircraftObj, aircraftId, targetPass = 5, options = {}) {
  if (!aircraftObj || !aircraftObj.airframeGroup) {
    throw new Error('escalateAircraftDetail requires a valid aircraft object with airframeGroup.');
  }

  const id = String(aircraftId || aircraftObj.id || 'sr71').toLowerCase();
  const pass = Math.max(1, Math.min(5, Math.floor(Number(targetPass) || 5)));
  const showOrdnance = options.showOrdnance !== false;
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  const airframe = aircraftObj.airframeGroup;
  const state = captureBaseSnapshot(aircraftObj, id);

  clearDynamicDetails(state, airframe);

  const textureRes = pass >= 5
    ? (options.textureRes || 2048)
    : pass >= 2
      ? (options.previewTextureRes || 1024)
      : 1024;
  const pbrBundle = pass >= 2 ? createAerospacePBR2KSet(id, { resolution: textureRes }) : null;
  const mats = pass >= 3 ? makeSharedMaterials(id, state.envMap) : null;

  // Step 1: Curvature-Preserving Box-Clamped Subdivision & Material Upgrade
  for (const rec of state.originalRecords) {
    const mesh = rec.mesh;
    mesh.visible = rec.origVisible;

    if (pass === 1) {
      mesh.geometry = rec.origGeo;
      mesh.material = rec.origMat;
      continue;
    }

    if (pass === 2) {
      mesh.geometry = rec.origGeo;
      mesh.material = rec.isSkin
        ? getUpgradedSkinMaterial(state, rec.origMat, pbrBundle, false)
        : rec.origMat;
      continue;
    }

    if (rec.isOldPlaceholderSeat) {
      mesh.visible = false;
      continue;
    }

    if (rec.isCanopy) {
      mesh.geometry = rec.origGeo;
      mesh.material = mats.canopyGlass;
      mesh.renderOrder = 4;
      continue;
    }

    if (rec.isSubdividable) {
      if (pass === 3 || pass === 4) {
        if (!rec.cachedGeoPass3) {
          // Calibrate Pass 3 so EVERY aircraft hits 55K-95K tris cleanly (incl. B-2A & F-22A!)
          const iters3 = ((id === 'b2' && rec.baseTris >= 500) || (id === 'f22' && rec.baseTris >= 500)) ? 2 : 1;
          rec.cachedGeoPass3 = subdivideSmoothBufferGeometry(rec.origGeo, iters3, {
            curvatureAlpha: 0.44,
            maxDisplacementFraction: 0.048,
            clampToOriginalBounds: true
          });
        }
        mesh.geometry = rec.cachedGeoPass3;
      } else {
        // Pass 5: Hero cinema second-stage curvature subdivision (150K-340K+ tris!)
        if (!rec.cachedGeoPass5) {
          if (!rec.cachedGeoPass3) {
            const iters3 = ((id === 'b2' && rec.baseTris >= 500) || (id === 'f22' && rec.baseTris >= 500)) ? 2 : 1;
            rec.cachedGeoPass3 = subdivideSmoothBufferGeometry(rec.origGeo, iters3, {
              curvatureAlpha: 0.44,
              maxDisplacementFraction: 0.048,
              clampToOriginalBounds: true
            });
          }
          const doExtraIter = (id === 'b2')
            ? (rec.baseTris >= 500)
            : (id === 'f22')
              ? (rec.baseTris >= 220 && rec.baseTris < 500) || (rec.baseTris >= 800)
              : (rec.baseTris >= 220);
          rec.cachedGeoPass5 = doExtraIter
            ? subdivideSmoothBufferGeometry(rec.cachedGeoPass3, 1, {
              curvatureAlpha: 0.36,
              maxDisplacementFraction: 0.036,
              clampToOriginalBounds: true
            })
            : rec.cachedGeoPass3;
        }
        mesh.geometry = rec.cachedGeoPass5;
      }
    } else {
      mesh.geometry = rec.origGeo;
    }

    if (rec.isSkin) {
      mesh.material = getUpgradedSkinMaterial(state, rec.origMat, pbrBundle, pass >= 5);
    } else {
      mesh.material = rec.origMat;
    }
  }

  // Step 2: Construct Pass 3 / 4 / 5 Multi-Part Structural Assemblies
  if (pass >= 3) {
    const escGroup = new THREE.Group();
    escGroup.name = `escalator_details_${id}_pass${pass}`;
    state.escalatorGroup = escGroup;

    const cockpit = buildCockpitAssembly(id, mats);
    escGroup.add(cockpit);

    const propulsion = buildPropulsionAssembly(id, mats, state.kinematicRefs, state.spinningFans);
    escGroup.add(propulsion.root);
    state.attachedChildren.push(...propulsion.attached);

    if (pass >= 4) {
      const hwSuite = buildHardwareOrdnanceAndLights(
        id,
        mats,
        state.kinematicRefs,
        state.strobeMaterials,
        showOrdnance
      );
      escGroup.add(hwSuite.hwGroup);
      if (showOrdnance && hwSuite.ordGroup.children.length > 0) {
        escGroup.add(hwSuite.ordGroup);
      }
      escGroup.add(hwSuite.lightGroup);
      state.attachedChildren.push(...hwSuite.attached);

      const rivetTargets = { sr71: 4800, f22: 4000, f35: 3800, b2: 5400, f14: 4400 };
      const rivetCount = options.rivetCount ?? (rivetTargets[id] || 4000);
      const rivetBuild = buildSurfaceInstancedRivets(
        airframe,
        state.skinMeshes,
        state.safeBox,
        rivetCount,
        mats,
        id,
        state.kinematicRefs.f14SwingPivots
      );
      if (rivetBuild.staticRivets) {
        escGroup.add(rivetBuild.staticRivets);
      }
      state.attachedChildren.push(...rivetBuild.attached);
    }

    escGroup.traverse((obj) => {
      if (obj.isMesh && !(obj.userData && obj.userData.isInstancedRivets)) {
        const isGlow = obj.material && (obj.material.blending === THREE.AdditiveBlending || obj.material.transparent);
        obj.castShadow = !isGlow;
        obj.receiveShadow = true;
      }
    });

    airframe.add(escGroup);
  }

  state.currentPass = pass;
  state.currentTextureRes = textureRes;

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const audit = auditEscalatedAircraft(aircraftObj, id, pass);
  audit.build_ms = Number((t1 - t0).toFixed(1));
  audit.pass_spec = DETAIL_PASS_SPECS[pass];
  if (pbrBundle) {
    audit.pbr_metadata = pbrBundle.metadata;
  }
  return audit;
}

// ---------------------------------------------------------------------------
// Public API: auditEscalatedAircraft(aircraftObj, aircraftId, passLevel)
// ---------------------------------------------------------------------------

export function auditEscalatedAircraft(aircraftObj, aircraftId, passLevel) {
  const airframe = aircraftObj.airframeGroup;
  const state = aircraftObj.userData && aircraftObj.userData._escalatorState;
  const pass = passLevel ?? (state ? state.currentPass : 1);

  airframe.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(airframe.matrixWorld).invert();
  const relMat = new THREE.Matrix4();
  const box = new THREE.Box3();
  const v = new THREE.Vector3();

  let meshCount = 0;
  let meshTriangles = 0;
  let instancedTriangles = 0;
  let totalVertices = 0;
  let instancedRivets = 0;
  let subassemblyCount = 0;

  let activeTexRes = 0;
  let activePbrChannels = 0;
  const activeChannelNames = [];

  airframe.traverse((obj) => {
    if (!obj.visible) return;

    // Count genuine discrete named structural sub-assemblies (tagged subassemblies + original base airframe parts)
    if (obj.userData && (obj.userData.isSubassembly || obj.userData.isBaseAirframePart)) {
      subassemblyCount++;
    }

    if (!obj.isMesh || !obj.geometry) return;

    meshCount++;
    const geom = obj.geometry;
    const pos = geom.attributes.position;
    if (!pos) return;

    const trisOne = geom.index ? Math.floor(geom.index.count / 3) : Math.floor(pos.count / 3);
    if (obj.isInstancedMesh) {
      const count = obj.count || 0;
      instancedTriangles += trisOne * count;
      totalVertices += pos.count * count;
      if (obj.userData && obj.userData.isInstancedRivets) {
        instancedRivets += count;
      }
    } else {
      meshTriangles += trisOne;
      totalVertices += pos.count;
      // Fallback if audit called before escalateAircraftDetail tagged isBaseAirframePart
      if (!state) {
        subassemblyCount++;
      }
      relMat.multiplyMatrices(invRoot, obj.matrixWorld);
      for (let i = 0; i < pos.count; i++) {
        v.fromBufferAttribute(pos, i).applyMatrix4(relMat);
        box.expandByPoint(v);
      }
    }

    const mat = obj.material;
    if (mat && mat.map && mat.map.image) {
      const res = mat.map.image.width || 0;
      if (res >= activeTexRes) {
        const names = [];
        if (mat.map) names.push('map');
        if (mat.normalMap) names.push('normalMap');
        if (mat.roughnessMap) names.push('roughnessMap');
        if (mat.metalnessMap) names.push('metalnessMap');
        if (mat.aoMap) names.push('aoMap');
        if (mat.userData && mat.userData.ultraDetailEnabled && mat.userData.detailNormalMap) {
          names.push('detailNormalMap');
        }
        if (res > activeTexRes || names.length > activePbrChannels) {
          activeTexRes = res;
          activePbrChannels = names.length;
          activeChannelNames.length = 0;
          activeChannelNames.push(...names);
        }
      }
    }
  });

  const size = new THREE.Vector3();
  box.getSize(size);

  return {
    aircraft_id: String(aircraftId || aircraftObj.id || 'unknown').toLowerCase(),
    pass_level: pass,
    total_triangles: meshTriangles + instancedTriangles,
    mesh_triangles: meshTriangles,
    instanced_triangles: instancedTriangles,
    total_vertices: totalVertices,
    mesh_count: meshCount,
    instanced_rivets: instancedRivets,
    subassembly_count: subassemblyCount,
    texture_resolution: activeTexRes || (state ? state.currentTextureRes : 1024),
    pbr_channels: activePbrChannels,
    pbr_channel_names: activeChannelNames,
    box3_length_m: Number(size.z.toFixed(3)),
    box3_wingspan_m: Number(size.x.toFixed(3)),
    box3_height_m: Number(size.y.toFixed(3))
  };
}

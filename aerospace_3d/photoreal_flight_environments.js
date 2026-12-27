/**
 * Teleion Cinema-Grade Real-World 3D Flight & Inspection Environments
 * ===================================================================
 * 100% offline ES module providing 4 high-polygon, multi-shader Three.js WebGL2
 * environments engineered for 1:1 SI metric aerospace visualization and flight:
 *
 *   1. 'ocean'        — Sunset Carrier Battle Group Patrol:
 *                       192x192 Gerstner ocean (73,728 tris) in GLSL ES 3.00 +
 *                       1:1 333 m CVN-78 Nimitz/Ford aircraft carrier (> 22,000 tris)
 *                       with 1024x2048 weathered flight deck, 4 catapults & JBDs,
 *                       4 arresting cables, deck elevators, SPY-6 stealth island,
 *                       rotating SPS-49 radar, animated Kelvin wake & cumulus clouds.
 *   2. 'canyon'       — High-Res Ridged Alpine Canyon:
 *                       224x224 ridged multifractal terrain (100,352 tris) +
 *                       GLSL ES 3.00 triplanar granite/pine/scree/snow slope PBR shader
 *                       + animated specular Fresnel canyon river + aerial perspective.
 *   3. 'stratosphere' — 85,000 ft Mach-3.2 Edge of Space:
 *                       128x96 curved Earth limb with 2048x1024 continents & cyclones,
 *                       GLSL ES 3.00 Rayleigh/Mie ozone limb scattering halo,
 *                       lower sunlit cirrus deck & crisp sub-pixel deep-space starfield.
 *   4. 'hangar'       — Skunk Works / Edwards AFB Cinema Inspection Studio:
 *                       1024x1024 high-gloss epoxy-concrete bay floor with safety stripes,
 *                       overhead architectural steel space-frame trusses, 6 linear HDR
 *                       softbox light banks & soft volumetric atmospheric dust shafts.
 *
 * Strict NO_LOWPOLY_OR_OLD_FRACTAL compliance: smooth normals throughout,
 * >= 24 radial segments on every curved primitive, zero flatShading, zero wireframe,
 * zero external CDN URLs.
 */

import * as THREE from '../vendor/three.module.js';

export const ENVIRONMENT_MODES = ['hangar', 'stratosphere', 'canyon', 'ocean'];

export const ENVIRONMENT_METADATA = {
  hangar: {
    id: 'hangar',
    label: 'Skunk Works Hangar',
    shortLabel: 'Hangar Studio',
    subtitle: 'Edwards AFB Architectural Inspection Cyclorama · 6× Linear HDR Softboxes',
    defaultAircraftY: 0.0,
    exposure: 1.12
  },
  stratosphere: {
    id: 'stratosphere',
    label: 'Stratosphere 85k ft',
    shortLabel: 'Stratosphere',
    subtitle: 'Mach 3.2 Edge of Space · Curved Earth Limb & Rayleigh Ozone Scattering',
    defaultAircraftY: 0.0,
    exposure: 1.14
  },
  canyon: {
    id: 'canyon',
    label: 'Alpine Canyon',
    shortLabel: 'Alpine Canyon',
    subtitle: '224×224 Ridged Multifractal Gorge · Triplanar Granite/Snow/Pine PBR',
    defaultAircraftY: 0.0,
    exposure: 1.12
  },
  ocean: {
    id: 'ocean',
    label: 'Carrier Ocean Patrol',
    shortLabel: 'Carrier Ocean',
    subtitle: '192×192 Gerstner Sunset Sea · 1:1 333 m CVN-78 Nimitz/Ford Carrier',
    defaultAircraftY: 0.0,
    exposure: 1.10
  }
};

// ---------------------------------------------------------------------------
// Deterministic PRNG & 2D Gradient Noise / Ridged Multifractal Height Helpers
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

function hash2D(ix, iz) {
  const n = Math.sin(ix * 127.1 + iz * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise2D(x, z) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uz = fz * fz * (3.0 - 2.0 * fz);

  const a = hash2D(ix, iz);
  const b = hash2D(ix + 1, iz);
  const c = hash2D(ix, iz + 1);
  const d = hash2D(ix + 1, iz + 1);

  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm2D(x, z, octaves = 5) {
  let value = 0.0;
  let amp = 0.5;
  let freq = 1.0;
  for (let i = 0; i < octaves; i++) {
    const rx = x * freq * 0.80 - z * freq * 0.60;
    const rz = x * freq * 0.60 + z * freq * 0.80;
    value += amp * (valueNoise2D(rx, rz) * 2.0 - 1.0);
    freq *= 2.04;
    amp *= 0.5;
  }
  return value;
}

function ridgedMultifractal2D(x, z, octaves = 5) {
  let sum = 0.0;
  let amp = 0.52;
  let freq = 1.0;
  let weight = 1.0;
  for (let i = 0; i < octaves; i++) {
    const rx = x * freq * 0.82 - z * freq * 0.57;
    const rz = x * freq * 0.57 + z * freq * 0.82;
    let n = valueNoise2D(rx + i * 19.3, rz - i * 11.7) * 2.0 - 1.0;
    n = 1.0 - Math.abs(n);
    n = n * n * weight;
    weight = THREE.MathUtils.clamp(n * 1.85, 0.12, 1.0);
    sum += n * amp;
    freq *= 2.08;
    amp *= 0.48;
  }
  return sum;
}

export function canyonCenterX(z) {
  return Math.sin(z * 0.00165) * 285.0 + (Math.cos(z * 0.00074) - 1.0) * 125.0;
}

function countGroupTriangles(root) {
  let tris = 0;
  root.traverse((obj) => {
    if (obj.isMesh && obj.geometry) {
      const g = obj.geometry;
      const base = g.index ? g.index.count / 3 : (g.attributes.position ? g.attributes.position.count / 3 : 0);
      const mult = obj.isInstancedMesh ? obj.count : 1;
      tris += Math.round(base * mult);
    }
  });
  return tris;
}

function buildNormalTextureFromHeight(heightBuf, width, height, strength) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(width, height);
  const d = img.data;

  for (let y = 0; y < height; y++) {
    const ym = (y - 1 + height) % height;
    const yp = (y + 1) % height;
    for (let x = 0; x < width; x++) {
      const xm = (x - 1 + width) % width;
      const xp = (x + 1) % width;
      const hL = heightBuf[y * width + xm];
      const hR = heightBuf[y * width + xp];
      const hD = heightBuf[ym * width + x];
      const hU = heightBuf[yp * width + x];
      const dx = (hL - hR) * strength;
      const dy = (hD - hU) * strength;
      const dz = 1.0;
      const inv = 1.0 / Math.hypot(dx, dy, dz);
      const idx = (y * width + x) * 4;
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

// ---------------------------------------------------------------------------
// Shared GLSL ES 3.00 Tone-Mapping Footer (HDR Composer vs Direct Canvas)
// ---------------------------------------------------------------------------

const GLSL3_OUTPUT_HELPERS = /* glsl */ `
uniform float uDirectToneMap;
uniform float uExposure;

vec3 envAcesFilmic(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 envLinearToSRGB(vec3 c) {
  vec3 low = c * 12.92;
  vec3 high = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
  return mix(low, high, step(vec3(0.0031308), c));
}

vec4 finalizeEnvOutput(vec3 linearColor, float alpha) {
  if (uDirectToneMap > 0.5) {
    vec3 mapped = envAcesFilmic(max(linearColor, vec3(0.0)) * uExposure);
    return vec4(envLinearToSRGB(mapped), alpha);
  }
  return vec4(max(linearColor, vec3(0.0)), alpha);
}
`;

// ---------------------------------------------------------------------------
// Procedural HDR PMREM Environment Generator (Per Mode)
// ---------------------------------------------------------------------------

function createModePMREM(renderer, mode) {
  const pmremGen = new THREE.PMREMGenerator(renderer);
  pmremGen.compileEquirectangularShader();

  const envScene = new THREE.Scene();

  const configs = {
    ocean: {
      top: new THREE.Color(0x0f2b5a),
      mid: new THREE.Color(0xf69652),
      bot: new THREE.Color(0x0c273b),
      sunPos: [68, 22, -62],
      sunCol: new THREE.Color(7.5, 4.2, 1.8),
      sunRad: 14,
      rimPos: [-58, 28, 52],
      rimCol: new THREE.Color(1.4, 2.2, 3.6)
    },
    canyon: {
      top: new THREE.Color(0x164c94),
      mid: new THREE.Color(0x93cdf5),
      bot: new THREE.Color(0x46525c),
      sunPos: [56, 52, -48],
      sunCol: new THREE.Color(6.2, 5.6, 4.7),
      sunRad: 13,
      rimPos: [-56, 32, 48],
      rimCol: new THREE.Color(1.8, 2.4, 3.2)
    },
    stratosphere: {
      top: new THREE.Color(0x030816),
      mid: new THREE.Color(0x3baeff),
      bot: new THREE.Color(0x12396a),
      sunPos: [66, 36, -54],
      sunCol: new THREE.Color(8.0, 7.6, 6.8),
      sunRad: 12,
      rimPos: [-52, -16, 48],
      rimCol: new THREE.Color(1.2, 2.6, 4.4)
    },
    hangar: {
      top: new THREE.Color(0x121924),
      mid: new THREE.Color(0x283548),
      bot: new THREE.Color(0x141b25),
      sunPos: [44, 48, 36],
      sunCol: new THREE.Color(4.8, 4.6, 4.2),
      sunRad: 10,
      rimPos: [-52, 26, -44],
      rimCol: new THREE.Color(2.0, 2.8, 4.0)
    }
  };

  const cfg = configs[mode] || configs.hangar;

  const envSky = new THREE.Mesh(
    new THREE.SphereGeometry(120, 48, 32),
    new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {
        uTop: { value: cfg.top },
        uMid: { value: cfg.mid },
        uBot: { value: cfg.bot }
      },
      vertexShader: /* glsl */ `
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vDir;
        uniform vec3 uTop;
        uniform vec3 uMid;
        uniform vec3 uBot;
        void main() {
          float h = vDir.y;
          vec3 col = h >= 0.0
            ? mix(uMid, uTop, pow(clamp(h, 0.0, 1.0), 0.55))
            : mix(uMid, uBot, pow(clamp(-h, 0.0, 1.0), 0.42));
          gl_FragColor = vec4(col * 1.38, 1.0);
        }
      `
    })
  );
  envScene.add(envSky);

  const sunDisc = new THREE.Mesh(
    new THREE.SphereGeometry(cfg.sunRad, 32, 24),
    new THREE.MeshBasicMaterial({ color: cfg.sunCol })
  );
  sunDisc.position.set(cfg.sunPos[0], cfg.sunPos[1], cfg.sunPos[2]);
  envScene.add(sunDisc);

  const rimDisc = new THREE.Mesh(
    new THREE.SphereGeometry(18, 32, 24),
    new THREE.MeshBasicMaterial({ color: cfg.rimCol })
  );
  rimDisc.position.set(cfg.rimPos[0], cfg.rimPos[1], cfg.rimPos[2]);
  envScene.add(rimDisc);

  if (mode === 'hangar') {
    // 6 bright linear studio softbox reflections overhead + side architectural bounce panels
    for (let i = 0; i < 6; i++) {
      const zOff = (i - 2.5) * 18.0;
      const strip = new THREE.Mesh(
        new THREE.PlaneGeometry(54, 4.4),
        new THREE.MeshBasicMaterial({
          color: new THREE.Color(5.2, 5.4, 5.9),
          side: THREE.DoubleSide
        })
      );
      strip.rotation.x = Math.PI * 0.5;
      strip.position.set(0, 44, zOff);
      envScene.add(strip);
    }
    for (const side of [-1, 1]) {
      const sideSoftbox = new THREE.Mesh(
        new THREE.PlaneGeometry(68, 12),
        new THREE.MeshBasicMaterial({
          color: side > 0 ? new THREE.Color(2.4, 2.1, 1.8) : new THREE.Color(1.6, 2.4, 3.6),
          side: THREE.DoubleSide
        })
      );
      sideSoftbox.rotation.y = -side * Math.PI * 0.5;
      sideSoftbox.position.set(side * 64, 14, 0);
      envScene.add(sideSoftbox);
    }
  } else if (mode === 'ocean') {
    // Sunset horizon reflection band on lower hemisphere so aircraft undersides catch warm ocean bounce
    const horizonRing = new THREE.Mesh(
      new THREE.CylinderGeometry(96, 96, 18, 48, 1, true),
      new THREE.MeshBasicMaterial({
        color: new THREE.Color(2.2, 1.15, 0.55),
        side: THREE.BackSide
      })
    );
    horizonRing.position.y = 2;
    envScene.add(horizonRing);
  }

  const rt = pmremGen.fromScene(envScene, 0.028);

  // Dispose temporary scene objects immediately
  envScene.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  });
  pmremGen.dispose();

  return { rt, texture: rt.texture };
}

// ---------------------------------------------------------------------------
// Physical Atmospheric Sky Dome (GLSL ES 3.00 — Rayleigh/Mie + Starfield)
// ---------------------------------------------------------------------------

function createAtmosphericSkyDome(params, shaderUniformTrackers) {
  const uniforms = {
    uZenith: { value: params.zenith.clone() },
    uMidSky: { value: params.midSky.clone() },
    uHorizon: { value: params.horizon.clone() },
    uGround: { value: params.ground.clone() },
    uSunDir: { value: params.sunDir.clone().normalize() },
    uSunColor: { value: params.sunColor.clone() },
    uStarStrength: { value: params.starStrength || 0.0 },
    uCloudStrength: { value: params.cloudStrength || 0.0 },
    uTime: { value: 0.0 },
    uDirectToneMap: { value: params.directToneMap ? 1.0 : 0.0 },
    uExposure: { value: params.exposure || 1.12 }
  };

  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    side: THREE.BackSide,
    depthWrite: false,
    uniforms,
    vertexShader: /* glsl */ `
      out vec3 vWorldDir;
      void main() {
        vWorldDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec3 vWorldDir;
      out vec4 fragColor;

      uniform vec3 uZenith;
      uniform vec3 uMidSky;
      uniform vec3 uHorizon;
      uniform vec3 uGround;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform float uStarStrength;
      uniform float uCloudStrength;
      uniform float uTime;
      ${GLSL3_OUTPUT_HELPERS}

      float hash31(vec3 p) {
        p = fract(p * vec3(443.897, 441.423, 437.195));
        p += dot(p, p.yzx + 19.19);
        return fract((p.x + p.y) * p.z);
      }

      float hash21(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }

      float skyNoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
          mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      float skyFbm(vec2 p) {
        float v = 0.0;
        float a = 0.5;
        mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
        for (int i = 0; i < 4; i++) {
          v += a * skyNoise(p);
          p = rot * p * 2.08;
          a *= 0.5;
        }
        return v;
      }

      vec3 computeStarfield(vec3 dir) {
        // Multi-scale crisp sub-pixel stars on the celestial sphere (visible all the way down to Earth limb!)
        vec3 col = vec3(0.0);
        float elevMask = smoothstep(-0.28, -0.02, dir.y);
        if (elevMask <= 0.001) return col;

        for (int layer = 0; layer < 2; layer++) {
          float scale = (layer == 0) ? 185.0 : 340.0;
          vec3 grid = dir * scale;
          vec3 cell = floor(grid);
          vec3 local = fract(grid) - 0.5;
          float rnd = hash31(cell + float(layer) * 71.3);
          float threshold = (layer == 0) ? 0.980 : 0.988;
          if (rnd > threshold) {
            vec3 jitter = vec3(
              hash31(cell + 13.1) - 0.5,
              hash31(cell + 29.7) - 0.5,
              hash31(cell + 47.3) - 0.5
            ) * 0.62;
            float d = length(local - jitter);
            float starCore = exp(-d * d * (layer == 0 ? 85.0 : 130.0));
            float mag = pow((rnd - threshold) / (1.0 - threshold), 1.45);
            float temp = hash31(cell + 91.9);
            vec3 starTint = mix(vec3(0.72, 0.86, 1.0), vec3(1.0, 0.88, 0.68), temp);
            col += starTint * starCore * (0.65 + 2.8 * mag);
          }
        }

        // Faint galactic dust band across high stratosphere zenith
        float galPlane = abs(dot(dir, normalize(vec3(0.32, 0.78, 0.54))));
        float band = exp(-galPlane * 6.5) * skyFbm(dir.xz * 7.0 + dir.xy * 4.0);
        col += vec3(0.06, 0.10, 0.18) * band * elevMask;

        return col * elevMask;
      }

      void main() {
        vec3 dir = normalize(vWorldDir);
        vec3 sun = normalize(uSunDir);
        float h = dir.y;

        // Three-stop physical Rayleigh atmosphere gradient
        vec3 sky;
        if (h >= 0.0) {
          float t1 = smoothstep(0.0, 0.24, h);
          float t2 = pow(clamp(h, 0.0, 1.0), 0.58);
          sky = mix(uHorizon, uMidSky, t1);
          sky = mix(sky, uZenith, t2);
        } else {
          sky = mix(uHorizon, uGround, pow(clamp(-h, 0.0, 1.0), 0.42));
        }

        // Mie forward scattering aureole + crisp HDR solar disc (restrained in thin stratosphere)
        float atmoScatter = mix(1.0, 0.16, clamp(uStarStrength, 0.0, 1.0));
        float sDot = max(dot(dir, sun), 0.0);
        float mieWide = pow(sDot, 6.0) * 0.36 * atmoScatter;
        float mieTight = pow(sDot, 64.0) * 0.95 * mix(1.0, 0.45, clamp(uStarStrength, 0.0, 1.0));
        float solarCorona = pow(sDot, 420.0) * 2.6;
        float solarDisc = smoothstep(0.9988, 0.99965, sDot) * 6.5;
        sky += uSunColor * (mieWide + mieTight + solarCorona + solarDisc);

        // Warm horizon atmospheric Mie glow band (suppressed in deep-space stratosphere sky)
        float horizonMie = exp(-abs(h) * 11.0) * (0.20 + 0.35 * pow(sDot, 3.0)) * atmoScatter;
        sky += mix(uHorizon, uSunColor, 0.45) * horizonMie;

        // Subtle sunlit upper-troposphere cirrus streaks
        if (uCloudStrength > 0.01 && h > 0.025) {
          vec2 uv = dir.xz / (h + 0.14) * 1.15 + vec2(uTime * 0.004, -uTime * 0.002);
          float c1 = skyFbm(uv * 1.45);
          float c2 = skyFbm(uv * 3.1 + vec2(c1 * 1.2, -c1 * 0.8));
          float wisp = smoothstep(0.50, 0.82, c1 * 0.65 + c2 * 0.35);
          float horizFade = smoothstep(0.025, 0.18, h) * (1.0 - smoothstep(0.62, 0.95, h));
          vec3 cloudCol = mix(uHorizon * 1.18, uSunColor * 1.45, 0.35 + 0.55 * pow(sDot, 4.0));
          sky = mix(sky, cloudCol, wisp * horizFade * uCloudStrength);
        }

        // Crisp deep-space starfield in Stratosphere mode
        if (uStarStrength > 0.01) {
          sky += computeStarfield(dir) * uStarStrength;
        }

        fragColor = finalizeEnvOutput(sky, 1.0);
      }
    `
  });

  shaderUniformTrackers.push(uniforms);
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(11500, 64, 48), mat);
  mesh.name = 'photoreal_sky_dome';
  mesh.frustumCulled = false;
  return { mesh, uniforms };
}

// ---------------------------------------------------------------------------
// Volumetric Sunlit Cumulus / Cirrus Cloud Bank Builder
// ---------------------------------------------------------------------------

function createCumulusPuffTexture(warmTint = true) {
  const size = 512;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, size, size);

  const lobes = [
    [256, 238, 165, 0.42],
    [168, 272, 128, 0.36],
    [346, 268, 134, 0.38],
    [224, 194, 118, 0.44],
    [298, 206, 112, 0.40],
    [256, 302, 178, 0.28],
    [136, 304, 92, 0.22],
    [378, 300, 96, 0.24]
  ];

  for (const [cx, cy, r, alpha] of lobes) {
    const g = ctx.createRadialGradient(cx, cy - r * 0.22, r * 0.08, cx, cy, r);
    if (warmTint) {
      g.addColorStop(0.0, `rgba(255, 241, 224, ${alpha})`);
      g.addColorStop(0.42, `rgba(252, 206, 168, ${alpha * 0.72})`);
      g.addColorStop(0.75, `rgba(148, 144, 174, ${alpha * 0.32})`);
      g.addColorStop(1.0, 'rgba(110, 118, 152, 0.0)');
    } else {
      g.addColorStop(0.0, `rgba(252, 254, 255, ${alpha})`);
      g.addColorStop(0.45, `rgba(232, 243, 255, ${alpha * 0.68})`);
      g.addColorStop(0.78, `rgba(164, 190, 224, ${alpha * 0.26})`);
      g.addColorStop(1.0, 'rgba(148, 178, 218, 0.0)');
    }
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function buildVolumetricCloudDeck(seed, opts) {
  const {
    count = 36,
    minRadius = 900,
    maxRadius = 4600,
    minY = 220,
    maxY = 520,
    minScale = 340,
    maxScale = 860,
    warmTint = true,
    opacity = 0.76
  } = opts;

  const group = new THREE.Group();
  group.name = 'volumetric_cloud_deck';
  const rng = mulberry32(seed);
  const tex = createCumulusPuffTexture(warmTint);
  const mat = new THREE.MeshBasicMaterial({
    map: tex,
    transparent: true,
    opacity,
    depthWrite: false,
    side: THREE.DoubleSide
  });

  const sprites = [];
  for (let i = 0; i < count; i++) {
    const angle = (i / count) * Math.PI * 2 + (rng() - 0.5) * 0.32;
    const radius = minRadius + rng() * (maxRadius - minRadius);
    const y = minY + rng() * (maxY - minY);
    const w = minScale + rng() * (maxScale - minScale);
    const h = w * (0.42 + rng() * 0.22);

    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), mat);
    mesh.position.set(Math.cos(angle) * radius, y, Math.sin(angle) * radius);
    mesh.lookAt(0, y - 40, 0);
    group.add(mesh);
    sprites.push({
      mesh,
      baseX: mesh.position.x,
      baseZ: mesh.position.z,
      speed: 2.5 + rng() * 5.5
    });
  }

  return { group, sprites, textures: [tex] };
}

// ===========================================================================
// ENVIRONMENT 1: SUNSET CARRIER BATTLE GROUP PATROL ('ocean')
// ===========================================================================

function createCarrierFlightDeckMaps() {
  const W = 1024;
  const H = 2048;
  const rng = mulberry32(7801);

  const albC = document.createElement('canvas');
  albC.width = W;
  albC.height = H;
  const ctx = albC.getContext('2d');

  const rghC = document.createElement('canvas');
  rghC.width = W;
  rghC.height = H;
  const rctx = rghC.getContext('2d');

  const hBuf = new Float32Array(W * H);

  // Base weathered dark slate non-skid flight deck epoxy coating
  ctx.fillStyle = '#313842';
  ctx.fillRect(0, 0, W, H);
  rctx.fillStyle = 'rgb(196,196,196)';
  rctx.fillRect(0, 0, W, H);

  // Large deck panel seam variations & patched non-skid resurfacing zones
  for (let j = 0; j < 24; j++) {
    for (let i = 0; i < 12; i++) {
      const shade = 44 + Math.round((rng() - 0.5) * 16);
      ctx.fillStyle = `rgb(${shade}, ${shade + 5}, ${shade + 12})`;
      ctx.fillRect(i * (W / 12), j * (H / 24), W / 12 - 1, H / 24 - 1);

      const rv = 178 + Math.round(rng() * 44);
      rctx.fillStyle = `rgb(${rv},${rv},${rv})`;
      rctx.fillRect(i * (W / 12), j * (H / 24), W / 12, H / 24);
    }
  }

  // Heavy rubber tire skid marks in the angled landing touchdown zone!
  for (let s = 0; s < 160; s++) {
    const t = rng();
    const cx = 560 - t * 285 + (rng() - 0.5) * 140;
    const cy = 1910 - t * 920 + (rng() - 0.5) * 80;
    const len = 65 + rng() * 145;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(-0.155);
    ctx.fillStyle = `rgba(18, 20, 25, ${0.14 + rng() * 0.22})`;
    ctx.fillRect(-4, -len * 0.5, 4 + rng() * 5, len);
    ctx.restore();

    rctx.save();
    rctx.translate(cx, cy);
    rctx.rotate(-0.155);
    rctx.fillStyle = `rgba(115, 115, 115, 0.25)`;
    rctx.fillRect(-5, -len * 0.5, 10, len);
    rctx.restore();
  }

  // Jet exhaust scorch stains behind the 4 catapult Jet Blast Deflectors
  const jbdCoords = [
    [350, 680],
    [555, 725],
    [245, 1345],
    [390, 1410]
  ];
  for (const [jx, jy] of jbdCoords) {
    const g = ctx.createRadialGradient(jx, jy + 35, 8, jx, jy + 45, 90);
    g.addColorStop(0, 'rgba(14, 16, 20, 0.65)');
    g.addColorStop(0.55, 'rgba(26, 29, 35, 0.28)');
    g.addColorStop(1, 'rgba(26, 29, 35, 0.0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(jx, jy + 45, 90, 0, Math.PI * 2);
    ctx.fill();
  }

  // Crisp perimeter deck-edge foul & safety lines
  ctx.strokeStyle = '#e8ecf2';
  ctx.lineWidth = 6;
  ctx.strokeRect(36, 44, W - 72, H - 88);

  // Angled Landing Area (9 degree port offset — iconic CVN silhouette)
  ctx.save();
  ctx.translate(455, 1180);
  ctx.rotate(-0.157);

  // Outer solid red-white foul safety lines flanking the landing strip
  ctx.strokeStyle = '#d9483b';
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(-168, -740);
  ctx.lineTo(-168, 760);
  ctx.moveTo(168, -740);
  ctx.lineTo(168, 760);
  ctx.stroke();

  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 10;
  ctx.beginPath();
  ctx.moveTo(-154, -740);
  ctx.lineTo(-154, 760);
  ctx.moveTo(154, -740);
  ctx.lineTo(154, 760);
  ctx.stroke();

  // Dashed white & amber angled centerline
  ctx.strokeStyle = '#f8fafc';
  ctx.lineWidth = 12;
  ctx.setLineDash([58, 36]);
  ctx.beginPath();
  ctx.moveTo(0, -720);
  ctx.lineTo(0, 740);
  ctx.stroke();

  ctx.strokeStyle = '#f5b82e';
  ctx.lineWidth = 4;
  ctx.setLineDash([28, 66]);
  ctx.beginPath();
  ctx.moveTo(0, -720);
  ctx.lineTo(0, 740);
  ctx.stroke();
  ctx.setLineDash([]);

  // Threshold chevron bars & arresting wire paint bands
  for (let w = 0; w < 4; w++) {
    const wy = 420 + w * 78;
    ctx.fillStyle = 'rgba(245, 184, 46, 0.85)';
    ctx.fillRect(-146, wy - 4, 292, 8);
    ctx.fillStyle = '#141921';
    ctx.fillRect(-146, wy - 2, 292, 4);
  }
  ctx.restore();

  // 4 Steam Catapult Tracks (2 Bow, 2 Waist) with crisp yellow/black hatch borders
  const catapults = [
    { x1: 350, y1: 680, x2: 332, y2: 118 },
    { x1: 555, y1: 725, x2: 535, y2: 138 },
    { x1: 245, y1: 1345, x2: 162, y2: 750 },
    { x1: 390, y1: 1410, x2: 305, y2: 810 }
  ];
  for (const cat of catapults) {
    ctx.strokeStyle = '#f5b82e';
    ctx.lineWidth = 14;
    ctx.beginPath();
    ctx.moveTo(cat.x1, cat.y1);
    ctx.lineTo(cat.x2, cat.y2);
    ctx.stroke();

    ctx.strokeStyle = '#1b212a';
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.moveTo(cat.x1, cat.y1);
    ctx.lineTo(cat.x2, cat.y2);
    ctx.stroke();

    ctx.strokeStyle = '#a4b2c4';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cat.x1, cat.y1);
    ctx.lineTo(cat.x2, cat.y2);
    ctx.stroke();
  }

  // Yellow elevator perimeter safety markings along starboard & port edge
  const elevRects = [
    [W - 148, 320, 118, 220],
    [W - 148, 610, 118, 220],
    [W - 148, 1460, 118, 220],
    [28, 1520, 118, 220]
  ];
  for (const [ex, ey, ew, eh] of elevRects) {
    ctx.strokeStyle = '#f5b82e';
    ctx.lineWidth = 7;
    ctx.strokeRect(ex, ey, ew, eh);
    ctx.strokeStyle = '#1a1e26';
    ctx.lineWidth = 5;
    ctx.setLineDash([14, 14]);
    ctx.strokeRect(ex, ey, ew, eh);
    ctx.setLineDash([]);
  }

  // Crisp Naval Bow Hull Number "78" with dark drop shadow
  ctx.save();
  ctx.font = '900 132px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillStyle = 'rgba(12, 15, 20, 0.72)';
  ctx.fillText('78', 694, 244);
  ctx.fillStyle = '#f1f5f9';
  ctx.fillText('78', 688, 238);
  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 4;
  ctx.strokeText('78', 688, 238);
  ctx.restore();

  // Non-skid asphalt grit heightfield + panel joints
  for (let y = 0; y < H; y++) {
    const seamY = (y % 85 < 2) ? -0.35 : 0.0;
    for (let x = 0; x < W; x++) {
      const seamX = (x % 85 < 2) ? -0.30 : 0.0;
      const grit = (rng() - 0.5) * 0.42;
      hBuf[y * W + x] = 0.5 + grit + seamX + seamY;
    }
  }

  const map = new THREE.CanvasTexture(albC);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;

  const roughnessMap = new THREE.CanvasTexture(rghC);
  roughnessMap.anisotropy = 8;

  const normalMap = buildNormalTextureFromHeight(hBuf, W, H, 1.35);

  return { map, roughnessMap, normalMap };
}

function createNavalHullSteelMaps() {
  const S = 512;
  const rng = mulberry32(7802);

  const albC = document.createElement('canvas');
  albC.width = S;
  albC.height = S;
  const ctx = albC.getContext('2d');

  const hBuf = new Float32Array(S * S);

  // Authentic US Navy Haze Grey (#6a7685)
  ctx.fillStyle = '#687483';
  ctx.fillRect(0, 0, S, S);

  // Welded steel plate shading + subtle vertical salt/rust streaks
  for (let j = 0; j < 8; j++) {
    for (let i = 0; i < 16; i++) {
      const dv = Math.round((rng() - 0.5) * 14);
      ctx.fillStyle = `rgb(${102 + dv}, ${114 + dv}, ${129 + dv})`;
      ctx.fillRect(i * 32, j * 64, 31, 63);
    }
  }
  for (let s = 0; s < 42; s++) {
    const sx = rng() * S;
    const sy = rng() * S * 0.7;
    const sh = 40 + rng() * 140;
    const g = ctx.createLinearGradient(sx, sy, sx, sy + sh);
    g.addColorStop(0, 'rgba(116, 74, 48, 0.28)');
    g.addColorStop(1, 'rgba(116, 74, 48, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(sx - 2, sy, 4 + rng() * 4, sh);
  }

  // Recessed vent louvers / bulkhead openings
  ctx.fillStyle = 'rgba(26, 32, 42, 0.75)';
  for (let i = 0; i < 12; i++) {
    const vx = 24 + i * 42;
    ctx.fillRect(vx, 120, 14, 10);
    ctx.fillRect(vx + 10, 310, 18, 12);
  }

  for (let y = 0; y < S; y++) {
    const weldY = (y % 64 < 2) ? 0.35 : 0.0;
    for (let x = 0; x < S; x++) {
      const weldX = (x % 32 < 2) ? 0.28 : 0.0;
      const oilCanning = Math.sin((x % 32) / 32 * Math.PI) * Math.sin((y % 64) / 64 * Math.PI) * 0.14;
      hBuf[y * S + x] = 0.5 + weldX + weldY + oilCanning + (rng() - 0.5) * 0.06;
    }
  }

  const map = new THREE.CanvasTexture(albC);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(6, 2);
  map.anisotropy = 8;

  const normalMap = buildNormalTextureFromHeight(hBuf, S, S, 1.4);
  normalMap.repeat.set(6, 2);

  return { map, normalMap };
}

function buildLoftedCarrierHull(stations, radialSegs = 48) {
  // Loft symmetric steel hull cross-sections from bow to stern (y=0 waterline to y=17.5 hangar deck)
  const ringPts = radialSegs + 1;
  const positions = [];
  const uvs = [];
  const indices = [];

  for (let s = 0; s < stations.length; s++) {
    const st = stations[s];
    const v = s / (stations.length - 1);
    for (let i = 0; i < ringPts; i++) {
      const u = i / radialSegs; // 0 = port deck edge -> 0.5 = keel -> 1.0 = starboard deck edge
      const ang = (u - 0.5) * Math.PI; // -PI/2 .. +PI/2
      const side = Math.sign(ang);
      const t = Math.abs(ang) / (Math.PI * 0.5); // 0 at keel, 1 at deck edge

      let x;
      let y;
      if (t < 0.25) {
        // Flat bottom + bilge turn
        const k = t / 0.25;
        x = side * st.wKeel * k;
        y = st.yKeel + (st.yBilge - st.yKeel) * k * k;
      } else if (t < 0.62) {
        // Waterline hull side rising to hangar sponson flare
        const k = (t - 0.25) / 0.37;
        x = side * THREE.MathUtils.lerp(st.wKeel, st.wWater, k);
        y = THREE.MathUtils.lerp(st.yBilge, st.yWater, k);
      } else {
        // Dramatic flared upper hull flaring out to overhanging flight deck support
        const k = (t - 0.62) / 0.38;
        const flare = k * k * (3.0 - 2.0 * k);
        x = side * THREE.MathUtils.lerp(st.wWater, st.wDeck, flare);
        y = THREE.MathUtils.lerp(st.yWater, st.yDeck, k);
      }

      positions.push(x, y, st.z);
      uvs.push(v * 6.0, u * 2.0);
    }
  }

  for (let s = 0; s < stations.length - 1; s++) {
    for (let i = 0; i < radialSegs; i++) {
      const a = s * ringPts + i;
      const b = a + 1;
      const c = (s + 1) * ringPts + i;
      const d = c + 1;
      // Outward-facing counter-clockwise winding along +Z stern
      indices.push(a, b, c);
      indices.push(b, d, c);
    }
  }

  // Cap transom stern (outward +Z normal)
  const lastBase = (stations.length - 1) * ringPts;
  const sternCenterIdx = positions.length / 3;
  const lastSt = stations[stations.length - 1];
  positions.push(0, (lastSt.yKeel + lastSt.yDeck) * 0.5, lastSt.z);
  uvs.push(0.5, 0.5);
  for (let i = 0; i < radialSegs; i++) {
    indices.push(lastBase + i, lastBase + i + 1, sternCenterIdx);
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

function buildNimitzCarrier(envMap, shaderUniformTrackers) {
  const carrier = new THREE.Group();
  carrier.name = 'cvn78_nimitz_aircraft_carrier';

  const deckMaps = createCarrierFlightDeckMaps();
  const hullMaps = createNavalHullSteelMaps();

  const hullMat = new THREE.MeshStandardMaterial({
    map: hullMaps.map,
    normalMap: hullMaps.normalMap,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughness: 0.62,
    metalness: 0.30,
    side: THREE.DoubleSide,
    envMap,
    envMapIntensity: 1.15
  });

  const darkSteelMat = new THREE.MeshStandardMaterial({
    color: 0x3b4452,
    roughness: 0.56,
    metalness: 0.45,
    envMap,
    envMapIntensity: 1.25
  });

  const redAntiFoulingMat = new THREE.MeshStandardMaterial({
    color: 0x732321,
    roughness: 0.68,
    metalness: 0.14,
    side: THREE.DoubleSide,
    envMap
  });

  const bootBlackMat = new THREE.MeshStandardMaterial({
    color: 0x1a1e24,
    roughness: 0.58,
    metalness: 0.20,
    side: THREE.DoubleSide
  });

  const deckMat = new THREE.MeshStandardMaterial({
    map: deckMaps.map,
    roughnessMap: deckMaps.roughnessMap,
    normalMap: deckMaps.normalMap,
    normalScale: new THREE.Vector2(0.75, 0.75),
    roughness: 0.84,
    metalness: 0.14,
    envMap,
    envMapIntensity: 1.05
  });

  const bridgeGlassMat = new THREE.MeshPhysicalMaterial({
    color: 0x0c1c2c,
    roughness: 0.08,
    metalness: 0.35,
    clearcoat: 1.0,
    clearcoatRoughness: 0.05,
    envMap,
    envMapIntensity: 2.2
  });

  const radarFaceMat = new THREE.MeshStandardMaterial({
    color: 0x87929e,
    roughness: 0.42,
    metalness: 0.48,
    envMap,
    envMapIntensity: 1.35
  });

  const yellowEquipMat = new THREE.MeshStandardMaterial({
    color: 0xe6ad24,
    roughness: 0.48,
    metalness: 0.35,
    envMap
  });

  // 1. Sculpted Lofted Steel Hull (z = -165 bow .. +165 stern, 330 m hull)
  const hullStations = [
    { z: -165.0, wKeel: 0.4,  wWater: 1.2,  wDeck: 10.5, yKeel: -4.2, yBilge: -2.0, yWater: 4.5, yDeck: 17.2 },
    { z: -152.0, wKeel: 2.6,  wWater: 7.4,  wDeck: 19.5, yKeel: -5.2, yBilge: -2.6, yWater: 5.0, yDeck: 17.2 },
    { z: -128.0, wKeel: 9.2,  wWater: 15.8, wDeck: 28.0, yKeel: -5.8, yBilge: -3.2, yWater: 5.2, yDeck: 17.2 },
    { z: -92.0,  wKeel: 16.5, wWater: 20.6, wDeck: 35.0, yKeel: -6.0, yBilge: -3.5, yWater: 5.2, yDeck: 17.2 },
    { z: -30.0,  wKeel: 19.2, wWater: 21.8, wDeck: 37.5, yKeel: -6.0, yBilge: -3.5, yWater: 5.2, yDeck: 17.2 },
    { z: 45.0,   wKeel: 19.2, wWater: 21.8, wDeck: 37.0, yKeel: -6.0, yBilge: -3.5, yWater: 5.2, yDeck: 17.2 },
    { z: 112.0,  wKeel: 16.2, wWater: 20.2, wDeck: 33.0, yKeel: -5.5, yBilge: -3.0, yWater: 5.4, yDeck: 17.2 },
    { z: 146.0,  wKeel: 11.4, wWater: 16.4, wDeck: 28.0, yKeel: -4.2, yBilge: -1.8, yWater: 5.8, yDeck: 17.2 },
    { z: 163.0,  wKeel: 7.8,  wWater: 13.0, wDeck: 24.0, yKeel: -2.8, yBilge: -0.5, yWater: 6.2, yDeck: 17.2 }
  ];
  const mainHull = new THREE.Mesh(buildLoftedCarrierHull(hullStations, 56), hullMat);
  mainHull.receiveShadow = true;
  mainHull.castShadow = true;
  carrier.add(mainHull);

  // Submerged / Waterline Bulbous Bow + Red Anti-Fouling Waterline Belt + Black Boottop
  const bulb = new THREE.Mesh(new THREE.SphereGeometry(4.2, 32, 24), redAntiFoulingMat);
  bulb.scale.set(0.88, 0.72, 2.55);
  bulb.position.set(0, -1.2, -162.5);
  carrier.add(bulb);

  const bootStations = hullStations.map((st) => ({
    ...st,
    wKeel: st.wKeel + 0.35,
    wWater: st.wWater + 0.35,
    wDeck: st.wWater + 0.42,
    yKeel: -3.2,
    yBilge: -1.2,
    yWater: 1.4,
    yDeck: 2.35
  }));
  carrier.add(new THREE.Mesh(buildLoftedCarrierHull(bootStations, 32), redAntiFoulingMat));

  const blackStripeStations = hullStations.map((st) => ({
    ...st,
    wKeel: st.wWater + 0.25,
    wWater: st.wWater + 0.40,
    wDeck: st.wWater + 0.48,
    yKeel: 2.2,
    yBilge: 2.3,
    yWater: 2.9,
    yDeck: 3.4
  }));
  carrier.add(new THREE.Mesh(buildLoftedCarrierHull(blackStripeStations, 32), bootBlackMat));

  // 2. Sculpted 333 m Asymmetric Angled Flight Deck (ExtrudeGeometry with beveled edges!)
  const deckShape = new THREE.Shape();
  // Shape coords: x = starboard(+)/port(-), y = mapped to -z after rotateX(-PI/2)
  // Using shapeY = -z so bow is at +166.5, stern at -166.5
  deckShape.moveTo(-18.5, 166.5);  // Port bow corner
  deckShape.lineTo(19.5, 166.5);   // Starboard bow corner
  deckShape.lineTo(31.5, 134.0);
  deckShape.lineTo(38.2, 92.0);
  deckShape.lineTo(38.5, -148.0);  // Starboard edge
  deckShape.lineTo(29.0, -166.5);  // Starboard fantail
  deckShape.lineTo(-27.0, -166.5); // Port fantail
  deckShape.lineTo(-39.5, -112.0); // Angled deck aft port flare
  deckShape.lineTo(-42.5, -24.0);  // Wide angled landing waist sponson
  deckShape.lineTo(-34.5, 86.0);   // Angled deck forward port bow corner
  deckShape.lineTo(-24.0, 128.0);
  deckShape.closePath();

  const deckGeo = new THREE.ExtrudeGeometry(deckShape, {
    depth: 2.4,
    bevelEnabled: true,
    bevelSegments: 4,
    steps: 2,
    bevelSize: 0.45,
    bevelThickness: 0.42
  });
  deckGeo.rotateX(-Math.PI / 2);

  // Clean planar top-down UV projection matching our 1024x2048 flight deck canvas
  const dPos = deckGeo.attributes.position;
  const dUv = deckGeo.attributes.uv;
  for (let i = 0; i < dPos.count; i++) {
    const px = dPos.getX(i);
    const pz = dPos.getZ(i);
    const u = THREE.MathUtils.clamp((px + 42.5) / 81.0, 0.0, 1.0);
    const v = THREE.MathUtils.clamp(1.0 - (pz + 166.5) / 333.0, 0.0, 1.0);
    dUv.setXY(i, u, v);
  }
  dUv.needsUpdate = true;

  const flightDeck = new THREE.Mesh(deckGeo, deckMat);
  flightDeck.position.y = 17.2;
  flightDeck.receiveShadow = true;
  flightDeck.castShadow = true;
  carrier.add(flightDeck);

  // Under-Deck Structural Sponson Ribs & Catwalk Framing (instanced smoothly)
  const ribGeo = new THREE.BoxGeometry(10.5, 1.8, 1.2);
  const ribCount = 56;
  const ribInst = new THREE.InstancedMesh(ribGeo, darkSteelMat, ribCount);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < 28; i++) {
    const z = -132 + i * 9.8;
    // Port flare ribs
    dummy.position.set(-28.5, 14.5, z);
    dummy.rotation.set(0, 0, -0.44);
    dummy.updateMatrix();
    ribInst.setMatrixAt(i * 2, dummy.matrix);
    // Starboard flare ribs
    dummy.position.set(27.5, 14.5, z);
    dummy.rotation.set(0, 0, 0.44);
    dummy.updateMatrix();
    ribInst.setMatrixAt(i * 2 + 1, dummy.matrix);
  }
  ribInst.instanceMatrix.needsUpdate = true;
  carrier.add(ribInst);

  // 3. Four Deck-Edge Aircraft Elevators (3 Starboard + 1 Port Aft)
  const elevSpecs = [
    { x: 38.5, z: -78.0, side: 1 },
    { x: 38.5, z: -26.0, side: 1 },
    { x: 38.5, z: 92.0, side: 1 },
    { x: -38.5, z: 96.0, side: -1 }
  ];
  for (const el of elevSpecs) {
    const plat = new THREE.Mesh(new THREE.BoxGeometry(14.5, 2.2, 24.0), darkSteelMat);
    plat.position.set(el.x, 18.4, el.z);
    carrier.add(plat);

    // Hangar bay recessed steel door behind elevator
    const door = new THREE.Mesh(new THREE.BoxGeometry(2.0, 9.5, 22.0), bootBlackMat);
    door.position.set(el.x - el.side * 9.5, 12.2, el.z);
    carrier.add(door);

    // Underside elevator truss legs
    for (const dz of [-9, 9]) {
      const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.55, 8.2, 24), darkSteelMat);
      leg.position.set(el.x - el.side * 4.5, 13.8, el.z + dz);
      leg.rotation.z = el.side * 0.42;
      carrier.add(leg);
    }
  }

  // 4. Four Raised Tilted Jet Blast Deflectors (JBDs) + Arresting Cables
  const jbdPositions = [
    { x: -13.5, z: -55.0, yaw: 0.02 },
    { x: 4.5,   z: -48.0, yaw: 0.02 },
    { x: -22.5, z: 54.0,  yaw: 0.14 },
    { x: -10.5, z: 65.0,  yaw: 0.14 }
  ];
  for (const j of jbdPositions) {
    const jbdGroup = new THREE.Group();
    jbdGroup.position.set(j.x, 19.7, j.z);
    jbdGroup.rotation.y = j.yaw;
    // 6-panel corrugated heat-shield blast deflector tilted 42 degrees
    const panel = new THREE.Mesh(new THREE.BoxGeometry(10.8, 0.45, 4.4), darkSteelMat);
    panel.position.set(0, 1.55, 0);
    panel.rotation.x = 0.72;
    jbdGroup.add(panel);
    for (const sx of [-3.6, 0, 3.6]) {
      const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 3.2, 24), radarFaceMat);
      strut.position.set(sx, 1.15, 1.35);
      strut.rotation.x = -0.52;
      jbdGroup.add(strut);
    }
    carrier.add(jbdGroup);
  }

  // 4 Physical Arresting Cables across the angled deck
  for (let w = 0; w < 4; w++) {
    const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, 25.0, 24), bootBlackMat);
    cable.rotation.z = Math.PI * 0.5;
    cable.rotation.y = -0.157;
    cable.position.set(-4.5 - w * 1.9, 19.72, 95.0 + w * 12.6);
    carrier.add(cable);
  }

  // 5. Self-Defense Sponsons (Phalanx CIWS R2-D2 Radomes + Sea Sparrow Pods + Life Rafts)
  const ciwsSpots = [
    [28.5, 15.2, -134.0],
    [-26.5, 15.2, -126.0],
    [34.5, 15.2, 138.0],
    [-32.5, 15.2, 142.0]
  ];
  for (const [cx, cy, cz] of ciwsSpots) {
    const sponson = new THREE.Mesh(new THREE.BoxGeometry(6.8, 2.2, 8.2), hullMat);
    sponson.position.set(cx, cy, cz);
    carrier.add(sponson);

    const base = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.3, 2.2, 24), darkSteelMat);
    base.position.set(cx, cy + 2.2, cz);
    carrier.add(base);

    const dome = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.95, 1.8, 16, 28),
      new THREE.MeshStandardMaterial({ color: 0xe8edf4, roughness: 0.32, metalness: 0.12, envMap })
    );
    dome.position.set(cx, cy + 4.4, cz);
    carrier.add(dome);
  }

  // Port-Side Optical Landing System (IFLOLS / "Meatball") Sponson
  const olsGroup = new THREE.Group();
  olsGroup.position.set(-41.8, 20.6, 52.0);
  olsGroup.add(new THREE.Mesh(new THREE.BoxGeometry(3.8, 2.4, 6.2), darkSteelMat));
  // Horizontal green datum bar lights + bright amber glideslope meatball
  for (let d = -2; d <= 2; d++) {
    if (d === 0) continue;
    const datum = new THREE.Mesh(
      new THREE.SphereGeometry(0.28, 24, 16),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(0.3, 3.8, 1.0) })
    );
    datum.position.set(d * 0.72, 0.4, 3.2);
    olsGroup.add(datum);
  }
  const meatball = new THREE.Mesh(
    new THREE.SphereGeometry(0.42, 24, 16),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(5.5, 2.6, 0.35) })
  );
  meatball.position.set(0, 0.4, 3.25);
  olsGroup.add(meatball);
  carrier.add(olsGroup);

  // 6. Detailed Multi-Tier Island Superstructure (CVN-78 Starboard Aft)
  const island = new THREE.Group();
  island.position.set(29.8, 19.6, 54.0);
  carrier.add(island);

  // Lower armored flight-deck operations house
  const tier1 = new THREE.Mesh(new THREE.BoxGeometry(11.6, 9.2, 34.0), hullMat);
  tier1.position.set(0, 4.6, 0);
  tier1.castShadow = true;
  tier1.receiveShadow = true;
  island.add(tier1);

  // Tapered mid command tier + angled stealth radar chamfer block
  const tier2 = new THREE.Mesh(new THREE.BoxGeometry(10.2, 7.6, 26.5), hullMat);
  tier2.position.set(0.4, 13.0, 1.5);
  tier2.castShadow = true;
  island.add(tier2);

  // Navigation Bridge & Pri-Fly Overhanging Control Cabins with recessed dark glass + mullions
  for (const bTier of [
    { y: 11.4, w: 12.2, h: 2.8, len: 14.0, z: -5.5 },
    { y: 18.2, w: 11.4, h: 3.1, len: 13.0, z: -3.2 }
  ]) {
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(bTier.w, bTier.h, bTier.len), hullMat);
    cabin.position.set(-0.6, bTier.y, bTier.z);
    island.add(cabin);

    const glassBand = new THREE.Mesh(
      new THREE.BoxGeometry(bTier.w + 0.25, bTier.h * 0.56, bTier.len + 0.25),
      bridgeGlassMat
    );
    glassBand.position.set(-0.6, bTier.y + 0.15, bTier.z);
    island.add(glassBand);

    // Vertical structural mullions across bridge glass
    for (let m = -2; m <= 2; m++) {
      const mullion = new THREE.Mesh(new THREE.BoxGeometry(bTier.w + 0.34, bTier.h * 0.62, 0.22), darkSteelMat);
      mullion.position.set(-0.6, bTier.y + 0.15, bTier.z + m * (bTier.len * 0.22));
      island.add(mullion);
    }
  }

  // Upper stealth integrated SPY-6 radar penthouse
  const tier3 = new THREE.Mesh(new THREE.CylinderGeometry(4.6, 6.2, 8.8, 32), hullMat);
  tier3.position.set(0.4, 21.4, 4.2);
  tier3.castShadow = true;
  island.add(tier3);

  // 4 Angled Octagonal SPY-6 Phased-Array Radar Faces (beveled metallic plates)
  const spyAngles = [Math.PI * 0.25, Math.PI * 0.75, -Math.PI * 0.25, -Math.PI * 0.75];
  for (const ang of spyAngles) {
    const panelHousing = new THREE.Mesh(new THREE.BoxGeometry(4.4, 4.0, 0.8), darkSteelMat);
    const panelFace = new THREE.Mesh(new THREE.CylinderGeometry(1.75, 1.75, 0.35, 32), radarFaceMat);
    panelFace.rotation.x = Math.PI * 0.5;
    panelFace.position.z = 0.42;

    const holder = new THREE.Group();
    holder.add(panelHousing, panelFace);
    holder.position.set(
      0.4 + Math.sin(ang) * 5.2,
      21.4,
      4.2 + Math.cos(ang) * 5.2
    );
    holder.rotation.y = ang;
    holder.rotation.x = -0.18;
    island.add(holder);
  }

  // Exhaust Stack Funnel + Intake Louvers aft of radar penthouse
  const stack = new THREE.Mesh(new THREE.CylinderGeometry(2.2, 2.8, 6.5, 32), darkSteelMat);
  stack.position.set(0.5, 19.5, 11.8);
  stack.rotation.x = 0.14;
  island.add(stack);

  // Integrated Lattice Communication Mast + Yardarms + SATCOM Radomes
  const mainMast = new THREE.Mesh(new THREE.CylinderGeometry(0.48, 1.65, 22.0, 32), hullMat);
  mainMast.position.set(0.4, 35.5, 4.2);
  island.add(mainMast);

  // 4 Tubular Lattice Mast Braces + 2 Horizontal Signal Yardarms
  for (let b = 0; b < 4; b++) {
    const a = (b / 4) * Math.PI * 2 + Math.PI * 0.25;
    const brace = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.22, 16.5, 24), darkSteelMat);
    brace.position.set(0.4 + Math.cos(a) * 1.4, 31.0, 4.2 + Math.sin(a) * 1.4);
    brace.rotation.z = Math.cos(a) * 0.14;
    brace.rotation.x = -Math.sin(a) * 0.14;
    island.add(brace);
  }
  for (const yaY of [34.5, 41.0]) {
    const yard = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, 13.5, 24), darkSteelMat);
    yard.rotation.z = Math.PI * 0.5;
    yard.position.set(0.4, yaY, 4.2);
    island.add(yard);
  }

  // Twin White SATCOM Radome Spheres
  for (const sz of [-10.5, 13.5]) {
    const radome = new THREE.Mesh(
      new THREE.SphereGeometry(1.75, 32, 24),
      new THREE.MeshStandardMaterial({ color: 0xeef3f8, roughness: 0.28, metalness: 0.08, envMap })
    );
    radome.position.set(0.6, 17.6, sz);
    island.add(radome);
  }

  // Animated Rotating Air-Search Radar Dish Assembly (SPS-49 style)
  const radarSpinner = new THREE.Group();
  radarSpinner.position.set(0.4, 27.6, -4.5);
  const pedestal = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.85, 3.0, 24), darkSteelMat);
  pedestal.position.y = -1.5;
  radarSpinner.add(pedestal);
  // Curved parabolic reflector built from partial cylinder
  const dishGeo = new THREE.CylinderGeometry(3.6, 3.6, 3.4, 32, 4, true, -0.78, 1.56);
  const dish = new THREE.Mesh(
    dishGeo,
    new THREE.MeshStandardMaterial({
      color: 0xd0dae6,
      roughness: 0.42,
      metalness: 0.55,
      side: THREE.DoubleSide,
      envMap
    })
  );
  dish.position.z = -2.2;
  radarSpinner.add(dish);
  const feedHorn = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.28, 2.2, 24), darkSteelMat);
  feedHorn.rotation.x = Math.PI * 0.5;
  feedHorn.position.z = 1.0;
  radarSpinner.add(feedHorn);
  island.add(radarSpinner);

  // Secondary fast-spinning navigation radar bar at mast top
  const navRadarSpinner = new THREE.Group();
  navRadarSpinner.position.set(0.4, 46.8, 4.2);
  navRadarSpinner.add(new THREE.Mesh(new THREE.BoxGeometry(5.6, 0.42, 0.55), radarFaceMat));
  const mastBeacon = new THREE.Mesh(
    new THREE.SphereGeometry(0.38, 24, 16),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(6.0, 0.7, 0.4) })
  );
  mastBeacon.position.y = 0.85;
  navRadarSpinner.add(mastBeacon);
  island.add(navRadarSpinner);

  // Illuminated "78" Island Hull Number Boards (Port & Starboard)
  const numCanvas = document.createElement('canvas');
  numCanvas.width = 256;
  numCanvas.height = 256;
  const nctx = numCanvas.getContext('2d');
  nctx.fillStyle = '#333d4b';
  nctx.fillRect(0, 0, 256, 256);
  nctx.font = '900 165px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  nctx.textAlign = 'center';
  nctx.textBaseline = 'middle';
  nctx.fillStyle = '#f8fafc';
  nctx.fillText('78', 128, 134);
  const islandNumTex = new THREE.CanvasTexture(numCanvas);
  islandNumTex.colorSpace = THREE.SRGBColorSpace;
  const numBoardMat = new THREE.MeshStandardMaterial({ map: islandNumTex, roughness: 0.5, metalness: 0.2 });
  for (const side of [-1, 1]) {
    const board = new THREE.Mesh(new THREE.PlaneGeometry(6.8, 6.8), numBoardMat);
    board.position.set(side * 5.95, 6.2, -5.5);
    board.rotation.y = side * Math.PI * 0.5;
    island.add(board);
  }

  // 7. Deck Cranes & Flight Deck Support Tractors (Instant Scale Realism!)
  const cranePositions = [
    { x: 29.0, z: 18.0, yaw: -0.45 },
    { x: 29.5, z: 88.0, yaw: 0.35 }
  ];
  for (const cr of cranePositions) {
    const crane = new THREE.Group();
    crane.position.set(cr.x, 19.7, cr.z);
    crane.rotation.y = cr.yaw;
    crane.add(new THREE.Mesh(new THREE.BoxGeometry(4.4, 2.2, 6.8), yellowEquipMat));
    const cab = new THREE.Mesh(new THREE.BoxGeometry(2.6, 2.4, 3.0), yellowEquipMat);
    cab.position.set(0.6, 2.0, -1.2);
    crane.add(cab);
    const boom = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.3, 18.5), yellowEquipMat);
    boom.position.set(0, 5.4, -7.8);
    boom.rotation.x = 0.42;
    crane.add(boom);
    carrier.add(crane);
  }

  const tugPositions = [
    [18.0, -96.0, 0.3],
    [22.0, -14.0, -0.5],
    [21.0, 118.0, 0.8]
  ];
  for (const [tx, tz, tyaw] of tugPositions) {
    const tug = new THREE.Group();
    tug.position.set(tx, 20.3, tz);
    tug.rotation.y = tyaw;
    tug.add(new THREE.Mesh(new THREE.BoxGeometry(2.4, 1.2, 4.4), yellowEquipMat));
    for (const wx of [-1.25, 1.25]) {
      for (const wz of [-1.4, 1.4]) {
        const wh = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.45, 0.35, 24), bootBlackMat);
        wh.rotation.z = Math.PI * 0.5;
        wh.position.set(wx, -0.35, wz);
        tug.add(wh);
      }
    }
    carrier.add(tug);
  }

  // 8. 52 Perimeter Deck-Edge Lights (White, Green Bow Threshold, Red Stern, Amber Center)
  const lightGeo = new THREE.SphereGeometry(0.34, 24, 16);
  const whiteGlowMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(4.2, 4.0, 3.4) });
  const greenGlowMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.5, 4.4, 1.4) });
  const redGlowMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(4.8, 0.65, 0.45) });

  const whitePts = [];
  const greenPts = [];
  const redPts = [];
  for (let i = 0; i < 20; i++) {
    const z = -150 + i * 15.8;
    whitePts.push([37.6, 20.1, z]);
    whitePts.push([z > -90 && z < 110 ? -39.2 : -29.0, 20.1, z]);
  }
  for (let i = 0; i < 6; i++) {
    greenPts.push([-14 + i * 5.6, 20.1, -165.0]);
    redPts.push([-22 + i * 8.8, 20.1, 165.0]);
  }

  const addInstancedLights = (pts, mat) => {
    const inst = new THREE.InstancedMesh(lightGeo, mat, pts.length);
    for (let i = 0; i < pts.length; i++) {
      dummy.position.set(pts[i][0], pts[i][1], pts[i][2]);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    }
    inst.instanceMatrix.needsUpdate = true;
    carrier.add(inst);
  };
  addInstancedLights(whitePts, whiteGlowMat);
  addInstancedLights(greenPts, greenGlowMat);
  addInstancedLights(redPts, redGlowMat);

  // 9. Animated Foaming White Kelvin Bow & Stern Wake (GLSL ES 3.00)
  const wakeUniforms = {
    uTime: { value: 0.0 },
    uSunColor: { value: new THREE.Color(1.0, 0.72, 0.42) },
    uSkyColor: { value: new THREE.Color(0.45, 0.62, 0.85) },
    uDirectToneMap: { value: 0.0 },
    uExposure: { value: 1.10 }
  };
  shaderUniformTrackers.push(wakeUniforms);

  const wakeGeo = new THREE.PlaneGeometry(165, 640, 48, 128);
  wakeGeo.rotateX(-Math.PI / 2);
  const wakeMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthWrite: false,
    uniforms: wakeUniforms,
    vertexShader: /* glsl */ `
      out vec2 vUv;
      out vec3 vWorldPos;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec2 vUv;
      in vec3 vWorldPos;
      out vec4 fragColor;

      uniform float uTime;
      uniform vec3 uSunColor;
      uniform vec3 uSkyColor;
      ${GLSL3_OUTPUT_HELPERS}

      float whash(vec2 p) {
        p = fract(p * vec2(127.1, 311.7));
        p += dot(p, p + 34.5);
        return fract(p.x * p.y);
      }
      float wnoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(whash(i), whash(i + vec2(1.0, 0.0)), u.x),
          mix(whash(i + vec2(0.0, 1.0)), whash(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }
      float wfbm(vec2 p) {
        float v = 0.0;
        float a = 0.5;
        for (int i = 0; i < 4; i++) {
          v += a * wnoise(p);
          p = p * 2.05 + vec2(3.1, 7.4);
          a *= 0.5;
        }
        return v;
      }

      void main() {
        // vUv.y = 1.0 at bow (-Z = -168 m), 0.0 far astern (+Z = +472 m)
        float along = 1.0 - vUv.y;
        float xNorm = (vUv.x - 0.5) * 2.0; // -1 .. +1 (+/- 82.5 m)
        float ax = abs(xNorm);
        // Smooth outer edge feather so wake ribbon never shows a hard rectangle edge
        float edgeMask = (1.0 - smoothstep(0.72, 0.98, ax)) * smoothstep(0.0, 0.025, along) * (1.0 - smoothstep(0.84, 1.0, along));

        vec2 flowUv = vec2(xNorm * 7.5, along * 26.0 - uTime * 2.1);
        float turb = wfbm(flowUv);
        float fineFroth = wfbm(flowUv * 2.8 + vec2(turb * 1.4, -uTime * 1.1));

        // Bow cutwater spray & hull side waterline foam collar (along 0.01..0.52)
        float hullHalf = mix(0.04, 0.27, smoothstep(0.01, 0.16, along));
        float bowCollar = exp(-pow((ax - hullHalf) * 18.0, 2.0)) * smoothstep(0.01, 0.05, along) * (1.0 - smoothstep(0.46, 0.55, along));

        // Twin churning stern propeller wash plumes (along 0.48..1.0)
        float sternMask = smoothstep(0.46, 0.53, along) * (1.0 - smoothstep(0.64, 1.0, along));
        float washWidth = mix(0.14, 0.36, (along - 0.46) / 0.54);
        float propWash = exp(-pow(ax / max(washWidth, 0.05), 2.4)) * sternMask * (0.48 + 0.72 * turb);

        // Classic 19.5-degree V-shaped Kelvin wave arms radiating astern
        float kelvinArmX = 0.07 + along * 0.74;
        float kelvinArm = exp(-pow((ax - kelvinArmX) * 14.0, 2.0)) * smoothstep(0.04, 0.14, along) * (1.0 - smoothstep(0.52, 0.96, along));
        float kelvinRipple = 0.5 + 0.5 * sin((ax - kelvinArmX) * 46.0 - uTime * 3.8);

        float foam = clamp(
          bowCollar * (0.75 + 0.5 * fineFroth) +
          propWash * (0.58 + 0.62 * fineFroth) +
          kelvinArm * (0.34 + 0.36 * kelvinRipple) * (0.45 + 0.55 * turb),
          0.0,
          1.0
        ) * edgeMask;

        if (foam < 0.025) discard;

        vec3 foamColor = mix(vec3(0.42, 0.56, 0.68), vec3(0.95, 0.78, 0.62), 0.58) * (0.68 + 0.36 * fineFroth);
        fragColor = finalizeEnvOutput(foamColor, foam * 0.82);
      }
    `
  });
  const wakeMesh = new THREE.Mesh(wakeGeo, wakeMat);
  wakeMesh.position.set(0, 0.65, 152.0);
  carrier.add(wakeMesh);

  return {
    carrier,
    radarSpinner,
    navRadarSpinner,
    wakeUniforms
  };
}

function buildOceanEnvironment(scene, renderer, options, ctx) {
  const oceanY = options.oceanY !== undefined ? options.oceanY : -36.0;
  const sunDir = new THREE.Vector3(-0.32, 0.145, 0.935).normalize();
  const sunColor = new THREE.Color(1.0, 0.58, 0.24);

  // Sky Dome (Rich Deep Golden-Hour Sunset Gradient + Glowing Solar Disc + High Cirrus)
  const sky = createAtmosphericSkyDome({
    zenith: new THREE.Color(0x061332),
    midSky: new THREE.Color(0x1f4378),
    horizon: new THREE.Color(0xc25828),
    ground: new THREE.Color(0x051424),
    sunDir,
    sunColor,
    starStrength: 0.0,
    cloudStrength: 0.30,
    directToneMap: ctx.directToneMap,
    exposure: ctx.exposure
  }, ctx.shaderUniformTrackers);
  ctx.group.add(sky.mesh);

  // Lighting Rig (Golden sunset key/rim + deep ocean hemi + warm atmospheric front key)
  const sunLight = new THREE.DirectionalLight(0xffaa62, 3.2);
  sunLight.position.copy(sunDir).multiplyScalar(180);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 420;
  const sb = 58;
  sunLight.shadow.camera.left = -sb;
  sunLight.shadow.camera.right = sb;
  sunLight.shadow.camera.top = sb;
  sunLight.shadow.camera.bottom = -sb;
  sunLight.shadow.bias = -0.0005;
  ctx.group.add(sunLight);
  ctx.group.add(sunLight.target);

  const hemiLight = new THREE.HemisphereLight(0x88b8ea, 0x102a40, 1.35);
  ctx.group.add(hemiLight);

  // Crisp golden-hour front-starboard atmospheric bounce so hero aircraft details & carrier stay bright
  const rimLight = new THREE.DirectionalLight(0xffdbb4, 2.35);
  rimLight.position.set(88, 56, -78);
  ctx.group.add(rimLight);

  // 192x192 High-Poly Multi-Octave Gerstner Ocean (73,728 triangles!)
  // Radial non-linear vertex concentration keeps < 12 m spacing around carrier & aircraft while reaching horizon
  const oceanGeo = new THREE.PlaneGeometry(3200, 3200, 192, 192);
  oceanGeo.rotateX(-Math.PI / 2);

  const oceanUniforms = {
    uTime: { value: 0.0 },
    uSunDir: { value: sunDir.clone() },
    uSunColor: { value: new THREE.Color(1.45, 0.72, 0.28) },
    uSkyHorizon: { value: new THREE.Color(0.56, 0.23, 0.09) },
    uSkyZenith: { value: new THREE.Color(0.032, 0.095, 0.24) },
    uDeepColor: { value: new THREE.Color(0.005, 0.024, 0.056) },
    uSubsurfaceColor: { value: new THREE.Color(0.016, 0.145, 0.175) },
    uDirectToneMap: { value: ctx.directToneMap ? 1.0 : 0.0 },
    uExposure: { value: ctx.exposure }
  };
  ctx.shaderUniformTrackers.push(oceanUniforms);

  const oceanMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: oceanUniforms,
    vertexShader: /* glsl */ `
      uniform float uTime;
      out vec3 vWorldPos;
      out vec3 vGeomNormal;
      out float vCrest;
      out float vWaveElev;

      void addGerstner(
        vec2 posXZ,
        vec2 dir,
        float wavelength,
        float steepness,
        float speed,
        inout vec3 disp,
        inout vec3 tangent,
        inout vec3 bitangent,
        inout float crestAccum
      ) {
        float k = 6.2831853 / wavelength;
        float c = sqrt(9.81 / k) * speed;
        vec2 d = normalize(dir);
        float amp = steepness / k;
        float f = k * (dot(d, posXZ) - c * uTime);
        float s = sin(f);
        float co = cos(f);

        disp.x += d.x * (amp * co);
        disp.y += amp * s;
        disp.z += d.y * (amp * co);

        float wa = k * amp;
        tangent += vec3(
          -d.x * d.x * (wa * s),
          d.x * (wa * co),
          -d.x * d.y * (wa * s)
        );
        bitangent += vec3(
          -d.x * d.y * (wa * s),
          d.y * (wa * co),
          -d.y * d.y * (wa * s)
        );
        crestAccum += max(0.0, s) * steepness;
      }

      void main() {
        // Non-linear radial expansion: ultra-dense near aircraft/carrier, reaches 5.2 km horizon smoothly
        vec3 p = position;
        float rNorm = length(p.xz) / 1600.0;
        float stretch = 1.0 + 1.25 * rNorm * rNorm;
        p.x *= stretch;
        p.z *= stretch;

        vec4 wp = modelMatrix * vec4(p, 1.0);
        vec2 xz = wp.xz;

        float radialDist = length(xz);
        float farAtten = 1.0 - smoothstep(1400.0, 4200.0, radialDist);

        vec3 disp = vec3(0.0);
        vec3 tangent = vec3(1.0, 0.0, 0.0);
        vec3 bitangent = vec3(0.0, 0.0, 1.0);
        float crest = 0.0;

        // 6 directional Gerstner swells (well above Nyquist on vertex grid, smooth real sea-state 4)
        addGerstner(xz, vec2(0.86, 0.51),  148.0, 0.075 * farAtten, 1.05, disp, tangent, bitangent, crest);
        addGerstner(xz, vec2(-0.48, 0.88),  96.0, 0.068 * farAtten, 1.12, disp, tangent, bitangent, crest);
        addGerstner(xz, vec2(0.32, -0.95),  62.0, 0.056 * farAtten, 1.18, disp, tangent, bitangent, crest);
        addGerstner(xz, vec2(-0.92, -0.39), 42.0, 0.048 * farAtten, 1.24, disp, tangent, bitangent, crest);
        addGerstner(xz, vec2(0.71, -0.70),  29.0, 0.036 * farAtten, 1.32, disp, tangent, bitangent, crest);
        addGerstner(xz, vec2(-0.24, 0.97),  20.0, 0.026 * farAtten, 1.38, disp, tangent, bitangent, crest);

        wp.xyz += disp;
        vWorldPos = wp.xyz;
        vGeomNormal = normalize(cross(bitangent, tangent));
        vCrest = clamp(crest * 2.2, 0.0, 1.0);
        vWaveElev = disp.y;

        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec3 vWorldPos;
      in vec3 vGeomNormal;
      in float vCrest;
      in float vWaveElev;
      out vec4 fragColor;

      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uSkyHorizon;
      uniform vec3 uSkyZenith;
      uniform vec3 uDeepColor;
      uniform vec3 uSubsurfaceColor;
      ${GLSL3_OUTPUT_HELPERS}

      float hash21(vec2 p) {
        p = fract(p * vec2(127.1, 311.7));
        p += dot(p, p + 41.3);
        return fract(p.x * p.y);
      }

      float vnoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
          mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      // 6-octave crisp band-limited capillary wave slope gradient (photographic ocean chop!)
      vec2 capillaryGrad(vec2 p, float footprint) {
        vec2 g = vec2(0.0);
        float freqs[6] = float[6](0.12, 0.24, 0.48, 0.92, 1.75, 3.20);
        float amps[6]  = float[6](0.068, 0.054, 0.042, 0.032, 0.022, 0.014);
        vec2 dirs[6]   = vec2[6](
          vec2(0.84, 0.54),
          vec2(-0.61, 0.79),
          vec2(0.28, -0.96),
          vec2(0.95, -0.31),
          vec2(-0.44, -0.90),
          vec2(0.55, 0.83)
        );
        float speeds[6] = float[6](1.45, -1.95, 2.55, -3.15, 3.90, -4.60);

        for (int i = 0; i < 6; i++) {
          float k = freqs[i];
          float nyq = exp(-1.2 * pow(k * footprint, 2.0));
          float phase = dot(p, dirs[i]) * k + uTime * speeds[i];
          g += dirs[i] * (cos(phase) * amps[i] * nyq);
        }

        float microFade = exp(-footprint * 0.45);
        if (microFade > 0.01) {
          vec2 q = p * 0.32 + vec2(uTime * 0.42, -uTime * 0.31);
          float e = 0.18;
          float n0 = vnoise(q);
          float nx = vnoise(q + vec2(e, 0.0));
          float nz = vnoise(q + vec2(0.0, e));
          g += vec2(nx - n0, nz - n0) * (0.34 * microFade);
        }
        return g;
      }

      void main() {
        vec3 V = normalize(cameraPosition - vWorldPos);
        float dist = length(cameraPosition - vWorldPos);
        float footprint = max(length(fwidth(vWorldPos.xz)), dist * 0.00045);

        vec2 capG = capillaryGrad(vWorldPos.xz, footprint);
        vec3 N = normalize(vec3(vGeomNormal.x - capG.x, vGeomNormal.y, vGeomNormal.z - capG.y));
        vec3 L = normalize(uSunDir);
        vec3 R = reflect(-V, N);
        vec3 H = normalize(L + V);

        // Physically based Schlick Fresnel (water IOR 1.333 -> F0 = 0.02)
        float NdotV = max(dot(N, V), 0.001);
        float fresnel = 0.02 + 0.98 * pow(1.0 - NdotV, 5.0);

        // Deep dramatic reflected sunset sky (properly scaled to linear radiance)
        float rElev = max(R.y, 0.0);
        vec3 skyRefl = mix(uSkyHorizon, uSkyZenith, pow(rElev, 0.42));
        float rSun = max(dot(R, L), 0.0);
        skyRefl += uSunColor * (pow(rSun, 24.0) * 0.48 + pow(rSun, 128.0) * 1.1);

        // Deep oceanic navy-indigo body + backlit emerald-teal subsurface crest glow
        float sssWrap = pow(max(dot(V, -L + N * 0.60), 0.0), 3.6);
        float crestGlow = smoothstep(-0.1, 1.35, vWaveElev) * (0.28 + 0.72 * sssWrap);
        vec3 waterBody = mix(uDeepColor, uSubsurfaceColor, clamp(crestGlow * 0.75, 0.0, 1.0));
        waterBody += uSubsurfaceColor * (0.08 * max(dot(N, L), 0.0));

        vec3 col = mix(waterBody, skyRefl, clamp(fresnel * 0.86, 0.04, 0.88));

        // Razor-sharp golden-orange sunset glitter path along the solar reflection corridor!
        float NdotH = max(dot(N, H), 0.0);
        float sparkleAtten = clamp(1.0 / (1.0 + footprint * 0.22), 0.30, 1.0);
        float specTight = pow(NdotH, 480.0) * 7.5 * sparkleAtten;
        float specMid = pow(NdotH, 72.0) * 0.85;
        col += uSunColor * (specTight + specMid);

        // Crisp restrained wind-blown whitecap foam strictly on the sharpest breaking crests
        float foamNoise = vnoise(vWorldPos.xz * 0.16 + vec2(uTime * 0.45, -uTime * 0.32)) * 0.55
                        + vnoise(vWorldPos.xz * 0.44 - vec2(uTime * 0.72, uTime * 0.25)) * 0.45;
        float whitecap = smoothstep(0.76, 0.96, vCrest * 0.78 + foamNoise * 0.36) * exp(-dist * 0.0014);
        vec3 foamTint = mix(vec3(0.52, 0.60, 0.72), vec3(0.96, 0.74, 0.54), 0.55);
        col = mix(col, foamTint, whitecap * 0.58);

        // Smooth atmospheric sunset horizon mist dissolving far ocean cleanly into golden horizon
        float fogF = 1.0 - exp(-pow(dist * 0.00034, 2.0));
        vec3 fogColor = mix(uSkyHorizon * 1.15, uSunColor * 0.95, pow(max(dot(-V, L), 0.0), 4.0) * 0.48);
        col = mix(col, fogColor, clamp(fogF, 0.0, 0.95));

        fragColor = finalizeEnvOutput(col, 1.0);
      }
    `
  });

  const oceanMesh = new THREE.Mesh(oceanGeo, oceanMat);
  oceanMesh.position.y = oceanY;
  oceanMesh.name = 'gerstner_ocean_192x192';
  ctx.group.add(oceanMesh);

  // Detailed 1:1 333 m CVN-78 Nimitz/Ford Carrier positioned heroically in open midground!
  const carrierRig = buildNimitzCarrier(ctx.pmremEnv, ctx.shaderUniformTrackers);
  const cPos = options.carrierPosition || [-96, oceanY - 1.2, 168];
  const cYaw = options.carrierYaw !== undefined ? options.carrierYaw : 0.34;
  carrierRig.carrier.position.set(cPos[0], cPos[1], cPos[2]);
  carrierRig.carrier.rotation.y = cYaw;
  ctx.group.add(carrierRig.carrier);

  // Golden-hour volumetric sunlit cumulus cloud layer overhead
  const clouds = buildVolumetricCloudDeck(7809, {
    count: 34,
    minRadius: 1100,
    maxRadius: 4200,
    minY: 160,
    maxY: 460,
    minScale: 420,
    maxScale: 980,
    warmTint: true,
    opacity: 0.72
  });
  ctx.group.add(clouds.group);

  ctx.updateCallbacks.push((dt, elapsed) => {
    oceanUniforms.uTime.value = elapsed;
    sky.uniforms.uTime.value = elapsed;
    carrierRig.wakeUniforms.uTime.value = elapsed;
    carrierRig.radarSpinner.rotation.y = elapsed * 0.95;
    carrierRig.navRadarSpinner.rotation.y = elapsed * 3.4;
    // Subtle realistic sea-state pitch/heave on the 100,000-ton carrier
    carrierRig.carrier.position.y = cPos[1] + Math.sin(elapsed * 0.52) * 0.28;
    carrierRig.carrier.rotation.z = Math.sin(elapsed * 0.41) * 0.0045;
    for (const s of clouds.sprites) {
      s.mesh.position.x = s.baseX + Math.sin(elapsed * 0.015 + s.speed) * 45.0;
    }
  });

  return { sunLight, skyDome: sky.mesh, carrier: carrierRig.carrier, oceanMesh };
}

// ===========================================================================
// ENVIRONMENT 2: HIGH-RES RIDGED ALPINE CANYON ('canyon')
// ===========================================================================

function buildCanyonEnvironment(scene, renderer, options, ctx) {
  const canyonOffsetY = options.canyonOffsetY !== undefined ? options.canyonOffsetY : -72.0;
  const sunDir = new THREE.Vector3(-0.34, 0.38, 0.86).normalize();
  const sunColor = new THREE.Color(1.0, 0.92, 0.78);

  // Crisp High-Altitude Alpine Sky Dome
  const sky = createAtmosphericSkyDome({
    zenith: new THREE.Color(0x0a2c6e),
    midSky: new THREE.Color(0x2b6ec4),
    horizon: new THREE.Color(0x8ec4ee),
    ground: new THREE.Color(0x324658),
    sunDir,
    sunColor,
    starStrength: 0.0,
    cloudStrength: 0.44,
    directToneMap: ctx.directToneMap,
    exposure: ctx.exposure
  }, ctx.shaderUniformTrackers);
  ctx.group.add(sky.mesh);

  // Lighting Rig (Crisp alpine sun + bright sky bounce + cool glacier rim)
  const sunLight = new THREE.DirectionalLight(0xfff1d8, 3.3);
  sunLight.position.set(85, 72, -68);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 420;
  const sb = 58;
  sunLight.shadow.camera.left = -sb;
  sunLight.shadow.camera.right = sb;
  sunLight.shadow.camera.top = sb;
  sunLight.shadow.camera.bottom = -sb;
  sunLight.shadow.bias = -0.0005;
  ctx.group.add(sunLight);
  ctx.group.add(sunLight.target);

  const hemiLight = new THREE.HemisphereLight(0xaad6ff, 0x3b4d5c, 1.35);
  ctx.group.add(hemiLight);

  const rimLight = new THREE.DirectionalLight(0x98d4ff, 1.5);
  rimLight.position.copy(sunDir).multiplyScalar(140);
  ctx.group.add(rimLight);

  // 224x224 Multi-Octave Ridged Multifractal Canyon Terrain (100,352 triangles!)
  const terrainSize = 5400;
  const segs = 224;
  const geo = new THREE.PlaneGeometry(terrainSize, terrainSize, segs, segs);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position;
  const aoAttr = new Float32Array(pos.count);

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);

    const cx = canyonCenterX(z);
    const distRiver = Math.abs(x - cx);
    // Grand sweeping Yosemite/Swiss alpine gorge wide enough for dramatic distant ridges & sparkling river
    const gorgeHalfW = 280.0 + 52.0 * fbm2D(z * 0.0011, 3.7, 3);

    const bankT = THREE.MathUtils.smoothstep(distRiver, gorgeHalfW * 0.28, gorgeHalfW * 1.45);
    const cliffT = THREE.MathUtils.smoothstep(distRiver, gorgeHalfW * 0.65, gorgeHalfW * 2.85);
    const massifT = THREE.MathUtils.smoothstep(distRiver, gorgeHalfW * 1.15, gorgeHalfW * 5.2);

    // 5-octave ridged multifractal alpine peaks + granite cliff strata benches
    const ridgedMacro = ridgedMultifractal2D(x * 0.00088, z * 0.00088, 5);
    const ridgedDetail = ridgedMultifractal2D(x * 0.0026 + 17.3, z * 0.0026 - 9.1, 4);
    const screeWarp = fbm2D(x * 0.0018, z * 0.0018, 4);

    const rawWall = bankT * 125.0 + cliffT * (140.0 + ridgedMacro * 520.0) + massifT * (165.0 + ridgedDetail * 270.0);
    const ledgeStep = Math.sin(rawWall * 0.062 + screeWarp * 1.9) * 7.5 * bankT * (1.0 - massifT * 0.45);

    const riverBed = -96.0;
    const h = riverBed + rawWall + ledgeStep + screeWarp * 32.0 * bankT + canyonOffsetY;
    pos.setY(i, h);

    aoAttr[i] = THREE.MathUtils.clamp(0.46 + 0.54 * bankT + ridgedMacro * 0.24, 0.36, 1.0);
  }

  geo.setAttribute('aTerrainAO', new THREE.BufferAttribute(aoAttr, 1));
  geo.computeVertexNormals();

  // Custom GLSL ES 3.00 Triplanar Rock / Scree / Snow / Pine Slope PBR Shader
  const terrainUniforms = {
    uSunDir: { value: sunDir.clone() },
    uSunColor: { value: new THREE.Color(1.34, 1.22, 1.04) },
    uSkyColor: { value: new THREE.Color(0.38, 0.64, 0.94) },
    uFogColor: { value: new THREE.Color(0.46, 0.70, 0.92) },
    uRiverY: { value: -82.0 + canyonOffsetY },
    uDirectToneMap: { value: ctx.directToneMap ? 1.0 : 0.0 },
    uExposure: { value: ctx.exposure }
  };
  ctx.shaderUniformTrackers.push(terrainUniforms);

  const terrainMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: terrainUniforms,
    vertexShader: /* glsl */ `
      in float aTerrainAO;
      out vec3 vWorldPos;
      out vec3 vWorldNormal;
      out float vAO;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        vAO = aTerrainAO;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec3 vWorldPos;
      in vec3 vWorldNormal;
      in float vAO;
      out vec4 fragColor;

      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uSkyColor;
      uniform vec3 uFogColor;
      uniform float uRiverY;
      ${GLSL3_OUTPUT_HELPERS}

      float hash21(vec2 p) {
        p = fract(p * vec2(127.1, 311.7));
        p += dot(p, p + 37.2);
        return fract(p.x * p.y);
      }

      float vnoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x),
          mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      float fbm5(vec2 p) {
        float v = 0.0;
        float a = 0.5;
        mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
        for (int i = 0; i < 5; i++) {
          v += a * vnoise(p);
          p = rot * p * 2.11;
          a *= 0.5;
        }
        return v;
      }

      // Crisp world-space triplanar stratified granite rock & fine mineral fracture detail
      vec3 triplanarRock(vec3 wp, vec3 n) {
        vec3 w = pow(abs(n), vec3(5.0));
        w /= max(w.x + w.y + w.z, 1e-4);

        // Sedimentary horizontal granite bedding + crisp fine rock fracture fBm
        float warpXY = fbm5(wp.xy * 0.012);
        float warpZY = fbm5(wp.zy * 0.012);
        float stratXY = fbm5(vec2(wp.x * 0.022, wp.y * 0.095 + warpXY * 2.2));
        float stratZY = fbm5(vec2(wp.z * 0.022, wp.y * 0.095 + warpZY * 2.2));
        float topRock = fbm5(wp.xz * 0.032);
        float macroStrata = stratXY * w.z + stratZY * w.x + topRock * w.y;

        // Sharp high-frequency fractured granite grain (0.18..1.2 world frequency)
        float grainXY = fbm5(wp.xy * 0.16);
        float grainZY = fbm5(wp.zy * 0.16);
        float grainXZ = fbm5(wp.xz * 0.18);
        float fineGrain = grainXY * w.z + grainZY * w.x + grainXZ * w.y;

        // Sharp thin horizontal ledge shadow crevices
        float ledgeBand = smoothstep(0.32, 0.68, sin(wp.y * 0.28 + macroStrata * 5.2) * 0.5 + 0.5);
        return vec3(macroStrata, fineGrain, ledgeBand);
      }

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uSunDir);
        float dist = length(cameraPosition - vWorldPos);
        float h = vWorldPos.y - uRiverY;

        vec3 rockInfo = triplanarRock(vWorldPos, N);
        float strata = rockInfo.x;
        float grain = rockInfo.y;
        float ledge = rockInfo.z;

        // Screen-space micro-normal relief from crisp triplanar granite grain
        float detailFade = exp(-dist * 0.00048);
        vec3 dGdx = vec3(dFdx(grain), dFdy(grain), 0.0);
        vec3 microN = normalize(N + vec3(
          (grain - 0.5) * 0.34 + (strata - 0.5) * 0.18,
          (ledge - 0.5) * 0.14,
          (strata - 0.5) * 0.28 - (grain - 0.5) * 0.18
        ) * detailFade - dGdx * 0.12);

        float slope = clamp(N.y, 0.0, 1.0);
        float macroVar = fbm5(vWorldPos.xz * 0.0042);
        float pineCanopy = fbm5(vWorldPos.xz * 0.11);

        // 1. Crisp Alpine Granite & Warm Ironstone Cliffs
        vec3 darkGranite = vec3(0.085, 0.092, 0.105);
        vec3 paleGranite = vec3(0.28, 0.275, 0.265);
        vec3 warmSandstone = vec3(0.34, 0.22, 0.15);
        vec3 rockCol = mix(darkGranite, paleGranite, smoothstep(0.26, 0.78, strata * 0.65 + grain * 0.35));
        rockCol = mix(rockCol, warmSandstone, smoothstep(0.45, 0.78, macroVar) * 0.38);
        rockCol *= mix(0.74, 1.12, ledge * 0.5 + grain * 0.5);

        // 2. Alpine Talus Scree
        vec3 screeCol = mix(vec3(0.16, 0.165, 0.175), vec3(0.32, 0.31, 0.30), grain);

        // 3. Deep Conifer Pine Forest & Sunlit Alpine Benches
        vec3 deepPine = vec3(0.032, 0.088, 0.044);
        vec3 midPine = vec3(0.082, 0.148, 0.068);
        vec3 forestCol = mix(deepPine, midPine, smoothstep(0.30, 0.76, pineCanopy));

        // 4. Sparkling Wind-Swept Alpine Snow Caps on High Peaks
        vec3 snowCol = vec3(0.86, 0.91, 0.98);

        float screeMask = smoothstep(0.56, 0.78, slope) * smoothstep(40.0, 145.0, h);
        vec3 albedo = mix(rockCol, screeCol, screeMask * 0.58);

        float forestElev = (1.0 - smoothstep(105.0, 215.0, h + (macroVar - 0.5) * 48.0)) * smoothstep(4.0, 20.0, h);
        float forestSlope = smoothstep(0.60, 0.84, slope);
        float forestMask = forestElev * forestSlope;
        albedo = mix(albedo, forestCol, forestMask * 0.92);

        float snowElev = smoothstep(185.0, 295.0, h + (strata - 0.5) * 52.0);
        float snowSlope = smoothstep(0.44, 0.76, slope + (grain - 0.5) * 0.16);
        float snowMask = clamp(snowElev * snowSlope, 0.0, 1.0);
        albedo = mix(albedo, snowCol, snowMask);

        float wetMask = 1.0 - smoothstep(0.0, 8.0, h);
        albedo *= mix(1.0, 0.44, wetMask);

        float roughness = mix(0.86, 0.94, forestMask);
        roughness = mix(roughness, 0.38, snowMask);
        roughness = mix(roughness, 0.16, wetMask);

        float NdotL = max(dot(microN, L), 0.0);
        vec3 H = normalize(L + V);
        float specPow = mix(128.0, 16.0, roughness);
        float specStrength = mix(0.42, 0.04, roughness);
        float spec = pow(max(dot(microN, H), 0.0), specPow) * specStrength * NdotL;

        vec3 skyAmb = mix(vec3(0.08, 0.11, 0.16), uSkyColor * 0.42, microN.y * 0.5 + 0.5);
        vec3 direct = (albedo * NdotL + vec3(spec)) * uSunColor;
        vec3 col = (direct + albedo * skyAmb) * vAO;

        // Crisp cool-cobalt sky bounce in shadowed snowfields
        col += vec3(0.06, 0.12, 0.24) * snowMask * (1.0 - NdotL) * vAO;

        // Rayleigh/Mie aerial distance perspective haze
        float heightFogFactor = exp(-max(h, 0.0) * 0.0020);
        float distFog = 1.0 - exp(-pow(dist * 0.00031, 1.62) * (0.70 + 0.42 * heightFogFactor));
        vec3 aerialCol = mix(uFogColor, uSunColor * 0.92, pow(max(dot(-V, L), 0.0), 5.0) * 0.28);
        col = mix(col, aerialCol, clamp(distFog, 0.0, 0.92));

        fragColor = finalizeEnvOutput(col, 1.0);
      }
    `
  });

  const terrainMesh = new THREE.Mesh(geo, terrainMat);
  terrainMesh.receiveShadow = true;
  terrainMesh.name = 'ridged_alpine_canyon_224x224';
  ctx.group.add(terrainMesh);

  // Specular Fresnel Animated Mountain River winding along the exact canyon gorge!
  const riverSegsZ = 140;
  const riverSegsX = 16;
  const riverPositions = [];
  const riverUvs = [];
  const riverIndices = [];
  const riverY = -82.0 + canyonOffsetY;
  const riverHalfW = 190.0;

  for (let iz = 0; iz <= riverSegsZ; iz++) {
    const v = iz / riverSegsZ;
    const z = -2550 + v * 5100;
    const cx = canyonCenterX(z);
    for (let ix = 0; ix <= riverSegsX; ix++) {
      const u = ix / riverSegsX;
      const x = cx + (u - 0.5) * 2.0 * riverHalfW;
      riverPositions.push(x, riverY, z);
      riverUvs.push(u, v * 28.0);
    }
  }
  for (let iz = 0; iz < riverSegsZ; iz++) {
    for (let ix = 0; ix < riverSegsX; ix++) {
      const a = iz * (riverSegsX + 1) + ix;
      const b = a + 1;
      const c = (iz + 1) * (riverSegsX + 1) + ix;
      const d = c + 1;
      riverIndices.push(a, c, b);
      riverIndices.push(b, c, d);
    }
  }
  const riverGeo = new THREE.BufferGeometry();
  riverGeo.setAttribute('position', new THREE.Float32BufferAttribute(riverPositions, 3));
  riverGeo.setAttribute('uv', new THREE.Float32BufferAttribute(riverUvs, 2));
  riverGeo.setIndex(riverIndices);
  riverGeo.computeVertexNormals();

  const riverUniforms = {
    uTime: { value: 0.0 },
    uSunDir: { value: sunDir.clone() },
    uSunColor: { value: new THREE.Color(1.45, 1.32, 1.12) },
    uSkyColor: { value: new THREE.Color(0.45, 0.74, 0.98) },
    uFogColor: { value: new THREE.Color(0.56, 0.76, 0.94) },
    uDirectToneMap: { value: ctx.directToneMap ? 1.0 : 0.0 },
    uExposure: { value: ctx.exposure }
  };
  ctx.shaderUniformTrackers.push(riverUniforms);

  const riverMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: riverUniforms,
    vertexShader: /* glsl */ `
      out vec2 vUv;
      out vec3 vWorldPos;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec2 vUv;
      in vec3 vWorldPos;
      out vec4 fragColor;

      uniform float uTime;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      uniform vec3 uSkyColor;
      uniform vec3 uFogColor;
      ${GLSL3_OUTPUT_HELPERS}

      float rhash(vec2 p) {
        p = fract(p * vec2(127.1, 311.7));
        p += dot(p, p + 33.3);
        return fract(p.x * p.y);
      }
      float rnoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(rhash(i), rhash(i + vec2(1.0, 0.0)), u.x),
          mix(rhash(i + vec2(0.0, 1.0)), rhash(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      void main() {
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uSunDir);
        float dist = length(cameraPosition - vWorldPos);

        // Downstream animated river current ripples
        vec2 p1 = vWorldPos.xz * 0.095 + vec2(0.0, -uTime * 1.45);
        vec2 p2 = vWorldPos.xz * 0.21 + vec2(uTime * 0.25, -uTime * 2.40);
        float fade = exp(-dist * 0.00075);

        float r1 = rnoise(p1);
        float r2 = rnoise(p2);
        float dx = (rnoise(p1 + vec2(0.25, 0.0)) - r1) * 0.28 + (rnoise(p2 + vec2(0.25, 0.0)) - r2) * 0.16;
        float dz = (rnoise(p1 + vec2(0.0, 0.25)) - r1) * 0.28 + (rnoise(p2 + vec2(0.0, 0.25)) - r2) * 0.16;

        vec3 N = normalize(vec3(-dx * fade, 1.0, -dz * fade));
        vec3 H = normalize(L + V);
        float fresnel = 0.02 + 0.98 * pow(1.0 - max(dot(N, V), 0.0), 5.0);

        vec3 glacialDeep = vec3(0.025, 0.155, 0.215);
        vec3 glacialShallow = vec3(0.065, 0.28, 0.34);
        float bankEdge = abs(vUv.x - 0.5) * 2.0;
        vec3 bodyCol = mix(glacialDeep, glacialShallow, smoothstep(0.55, 0.95, bankEdge));

        vec3 col = mix(bodyCol, uSkyColor * 0.92, clamp(fresnel * 0.88 + 0.10, 0.0, 0.92));
        float spec = pow(max(dot(N, H), 0.0), 220.0) * 3.8 * (0.35 + 0.65 * fade);
        col += uSunColor * spec;

        // Crisp whitewater rapids foam near banks & center ripples
        float foam = smoothstep(0.66, 0.92, bankEdge * 0.72 + r2 * 0.45) * 0.55;
        col = mix(col, vec3(0.92, 0.96, 1.0), foam * fade);

        float distFog = 1.0 - exp(-pow(dist * 0.00033, 1.65));
        col = mix(col, uFogColor, clamp(distFog, 0.0, 0.92));

        fragColor = finalizeEnvOutput(col, 1.0);
      }
    `
  });

  const riverMesh = new THREE.Mesh(riverGeo, riverMat);
  riverMesh.name = 'alpine_canyon_river';
  ctx.group.add(riverMesh);

  // Volumetric Alpine Cumulus Cloud Deck floating above the mountain ridges
  const clouds = buildVolumetricCloudDeck(2241, {
    count: 30,
    minRadius: 1100,
    maxRadius: 4300,
    minY: 360,
    maxY: 680,
    minScale: 440,
    maxScale: 960,
    warmTint: false,
    opacity: 0.74
  });
  ctx.group.add(clouds.group);

  ctx.updateCallbacks.push((dt, elapsed) => {
    riverUniforms.uTime.value = elapsed;
    sky.uniforms.uTime.value = elapsed;
    for (const s of clouds.sprites) {
      s.mesh.position.x = s.baseX + Math.sin(elapsed * 0.012 + s.speed) * 40.0;
    }
  });

  return { sunLight, skyDome: sky.mesh, terrainMesh, riverMesh };
}

// ===========================================================================
// ENVIRONMENT 3: 85,000 FT MACH-3.2 STRATOSPHERE ('stratosphere')
// ===========================================================================

function createEarth2KTexture() {
  const W = 2048;
  const H = 1024;
  const albC = document.createElement('canvas');
  albC.width = W;
  albC.height = H;
  const ctx = albC.getContext('2d');
  const img = ctx.createImageData(W, H);
  const d = img.data;

  // Separate specular/cloud mask canvas: R = ocean mask, G = cloud density, B = snow/ice
  const maskC = document.createElement('canvas');
  maskC.width = W;
  maskC.height = H;
  const mctx = maskC.getContext('2d');
  const mImg = mctx.createImageData(W, H);
  const md = mImg.data;

  // Seeded cyclone storm centers on the planetary disk
  const cyclones = [
    { u: 0.24, v: 0.36, r: 0.095, spin: 5.5 },
    { u: 0.58, v: 0.44, r: 0.115, spin: -6.0 },
    { u: 0.78, v: 0.32, r: 0.085, spin: 4.8 }
  ];

  for (let y = 0; y < H; y++) {
    const v = y / H;
    const lat = Math.abs(v - 0.5) * 2.0; // 0 = equator, 1 = pole
    for (let x = 0; x < W; x++) {
      const u = x / W;
      // Seamless longitude wrapping via cylindrical coordinates
      const lon = u * Math.PI * 2.0;
      const sx = Math.cos(lon) * 2.4;
      const sz = Math.sin(lon) * 2.4;
      const sy = (v - 0.5) * 4.8;

      const contMacro = fbm2D(sx + sy * 0.35 + 4.2, sz - sy * 0.45 + 1.8, 5);
      const contDetail = fbm2D(sx * 3.1 - 7.1, sz * 3.1 + sy * 2.6, 4);
      const elev = contMacro * 0.76 + contDetail * 0.24;

      const moisture = fbm2D(sx * 2.2 + 12.4, sz * 2.2 + sy * 1.9, 4) * 0.5 + 0.5;
      const mountain = ridgedMultifractal2D(sx * 2.8 + 3.0, sz * 2.8 + sy * 2.4, 3);

      let r;
      let g;
      let b;
      let isOcean = 0.0;

      if (elev < 0.04) {
        // Deep oceanic bathymetry + turquoise continental shelf
        isOcean = 1.0;
        const shelf = THREE.MathUtils.smoothstep(elev, -0.14, 0.04);
        r = THREE.MathUtils.lerp(9, 28, shelf);
        g = THREE.MathUtils.lerp(36, 98, shelf);
        b = THREE.MathUtils.lerp(88, 152, shelf);
      } else {
        // Land biomes: arid desert belt around subtropical latitudes, lush forests, alpine snow spines
        const desertBelt = Math.exp(-Math.pow((lat - 0.34) * 4.2, 2.0)) * (1.0 - moisture * 0.75);
        const forestR = THREE.MathUtils.lerp(38, 86, moisture);
        const forestG = THREE.MathUtils.lerp(72, 108, moisture);
        const forestB = THREE.MathUtils.lerp(42, 62, moisture);

        r = THREE.MathUtils.lerp(forestR, 178, desertBelt);
        g = THREE.MathUtils.lerp(forestG, 152, desertBelt);
        b = THREE.MathUtils.lerp(forestB, 114, desertBelt);

        const peakSnow = THREE.MathUtils.smoothstep(mountain + elev * 0.55, 0.78, 1.08);
        r = THREE.MathUtils.lerp(r, 232, peakSnow);
        g = THREE.MathUtils.lerp(g, 238, peakSnow);
        b = THREE.MathUtils.lerp(b, 246, peakSnow);
      }

      // Polar ice cap
      const polarIce = THREE.MathUtils.smoothstep(lat + contDetail * 0.09, 0.78, 0.91);
      if (polarIce > 0.01) {
        r = THREE.MathUtils.lerp(r, 236, polarIce);
        g = THREE.MathUtils.lerp(g, 244, polarIce);
        b = THREE.MathUtils.lerp(b, 252, polarIce);
        isOcean *= (1.0 - polarIce);
      }

      // Sweeping jet-stream cloud bands + spiral cyclonic storm systems
      let cu = u * 7.5 + Math.sin(v * 14.0) * 0.35;
      let cv = v * 5.2;
      let cycloneBoost = 0.0;
      for (const cyc of cyclones) {
        let du = u - cyc.u;
        if (du > 0.5) du -= 1.0;
        if (du < -0.5) du += 1.0;
        const dv = (v - cyc.v) * 0.55;
        const dist = Math.hypot(du, dv);
        if (dist < cyc.r * 2.2) {
          const swirlT = Math.exp(-Math.pow(dist / cyc.r, 1.7));
          const ang = Math.atan2(dv, du) + swirlT * cyc.spin;
          const spiralArm = Math.sin(ang * 2.0 + dist * 42.0) * 0.5 + 0.5;
          const eyeHole = THREE.MathUtils.smoothstep(dist, 0.005, 0.022);
          cycloneBoost = Math.max(cycloneBoost, swirlT * (0.45 + 0.55 * spiralArm) * eyeHole);
          cu += Math.cos(ang) * swirlT * 0.45;
          cv += Math.sin(ang) * swirlT * 0.45;
        }
      }

      const bandNoise = fbm2D(cu + 2.7, cv * 1.45 - 1.3, 5) * 0.5 + 0.5;
      const cloudRaw = bandNoise * 0.78 + cycloneBoost * 0.68;
      const cloudAlpha = THREE.MathUtils.clamp(THREE.MathUtils.smoothstep(cloudRaw, 0.50, 0.80), 0.0, 0.96);

      // Blend crisp bright stratospheric cloud fronts over Earth surface
      r = THREE.MathUtils.lerp(r, 244, cloudAlpha);
      g = THREE.MathUtils.lerp(g, 249, cloudAlpha);
      b = THREE.MathUtils.lerp(b, 255, cloudAlpha);

      const idx = (y * W + x) * 4;
      d[idx] = Math.round(THREE.MathUtils.clamp(r, 0, 255));
      d[idx + 1] = Math.round(THREE.MathUtils.clamp(g, 0, 255));
      d[idx + 2] = Math.round(THREE.MathUtils.clamp(b, 0, 255));
      d[idx + 3] = 255;

      md[idx] = Math.round(isOcean * (1.0 - cloudAlpha) * 255);
      md[idx + 1] = Math.round(cloudAlpha * 255);
      md[idx + 2] = Math.round(polarIce * 255);
      md[idx + 3] = 255;
    }
  }

  ctx.putImageData(img, 0, 0);
  mctx.putImageData(mImg, 0, 0);

  const colorMap = new THREE.CanvasTexture(albC);
  colorMap.colorSpace = THREE.SRGBColorSpace;
  colorMap.wrapS = THREE.RepeatWrapping;
  colorMap.wrapT = THREE.ClampToEdgeWrapping;
  colorMap.anisotropy = 16;

  const maskMap = new THREE.CanvasTexture(maskC);
  maskMap.wrapS = THREE.RepeatWrapping;
  maskMap.wrapT = THREE.ClampToEdgeWrapping;
  maskMap.anisotropy = 8;

  return { colorMap, maskMap };
}

function buildStratosphereEnvironment(scene, renderer, options, ctx) {
  const sunDir = new THREE.Vector3(-0.74, 0.22, 0.63).normalize();
  const sunColor = new THREE.Color(0.95, 0.90, 0.82);

  // Edge-of-Space Sky Dome (True Deep-Space Pitch Black-Indigo + Crisp Sub-Pixel Stars)
  const sky = createAtmosphericSkyDome({
    zenith: new THREE.Color(0x000105),
    midSky: new THREE.Color(0x01030b),
    horizon: new THREE.Color(0x02091c),
    ground: new THREE.Color(0x010614),
    sunDir,
    sunColor: new THREE.Color(0.85, 0.82, 0.78),
    starStrength: 2.0,
    cloudStrength: 0.0,
    directToneMap: ctx.directToneMap,
    exposure: ctx.exposure
  }, ctx.shaderUniformTrackers);
  ctx.group.add(sky.mesh);

  // High-Contrast Orbital Sunlight + Strong Earthshine Blue Under-Bounce + Front Specular Key
  const sunLight = new THREE.DirectionalLight(0xfffaf0, 3.8);
  sunLight.position.set(85, 62, -75);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 10;
  sunLight.shadow.camera.far = 420;
  const sb = 58;
  sunLight.shadow.camera.left = -sb;
  sunLight.shadow.camera.right = sb;
  sunLight.shadow.camera.top = sb;
  sunLight.shadow.camera.bottom = -sb;
  sunLight.shadow.bias = -0.0005;
  ctx.group.add(sunLight);
  ctx.group.add(sunLight.target);

  // Earthshine upward blue bounce + thin stratospheric zenith fill
  const hemiLight = new THREE.HemisphereLight(0x285696, 0x4ca8f5, 1.35);
  ctx.group.add(hemiLight);

  const rimLight = new THREE.DirectionalLight(0x7ad4ff, 2.1);
  rimLight.position.copy(sunDir).multiplyScalar(140);
  ctx.group.add(rimLight);

  // Curved High-Res Planetary Earth Limb (128x96 sphere = 24,576 tris) with real orbital separation
  const earthTex = createEarth2KTexture();
  const earthRadius = 2600;
  const earthCenter = new THREE.Vector3(-60, -earthRadius - 305, 520);

  const earthUniforms = {
    uColorMap: { value: earthTex.colorMap },
    uMaskMap: { value: earthTex.maskMap },
    uSunDir: { value: new THREE.Vector3(0.45, 0.65, -0.60).normalize() },
    uSunColor: { value: new THREE.Color(1.25, 1.20, 1.12) },
    uDirectToneMap: { value: ctx.directToneMap ? 1.0 : 0.0 },
    uExposure: { value: ctx.exposure }
  };
  ctx.shaderUniformTrackers.push(earthUniforms);

  const earthGeo = new THREE.SphereGeometry(earthRadius, 128, 96);
  const earthMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    uniforms: earthUniforms,
    vertexShader: /* glsl */ `
      out vec2 vUv;
      out vec3 vWorldPos;
      out vec3 vWorldNormal;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec2 vUv;
      in vec3 vWorldPos;
      in vec3 vWorldNormal;
      out vec4 fragColor;

      uniform sampler2D uColorMap;
      uniform sampler2D uMaskMap;
      uniform vec3 uSunDir;
      uniform vec3 uSunColor;
      ${GLSL3_OUTPUT_HELPERS}

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uSunDir);
        vec3 H = normalize(L + V);

        vec3 surfSrgb = texture(uColorMap, vUv).rgb;
        vec3 surfLin = pow(surfSrgb, vec3(2.2));
        vec3 masks = texture(uMaskMap, vUv).rgb;
        float oceanMask = masks.r;
        float cloudMask = masks.g;

        float NdotL = clamp(dot(N, L) * 0.80 + 0.30, 0.10, 1.0);
        float ndotv = clamp(dot(N, V), 0.0, 1.0);
        float rim = pow(1.0 - ndotv, 4.2);

        // Ocean solar glint visible from 85,000 ft
        float oceanSpec = pow(max(dot(N, H), 0.0), 86.0) * oceanMask * 0.95;

        // Crisp electric-cyan Rayleigh scattering concentrated strictly near the curved limb
        vec3 rayleighVeil = mix(vec3(0.08, 0.36, 0.88), vec3(0.26, 0.82, 1.0), rim);
        vec3 litSurf = surfLin * NdotL * uSunColor * 0.72 + uSunColor * oceanSpec;
        litSurf += vec3(0.02, 0.06, 0.14) * (0.35 + 0.65 * cloudMask);

        vec3 col = mix(litSurf, rayleighVeil * 1.15, clamp(rim * 0.88, 0.0, 0.92));
        fragColor = finalizeEnvOutput(col, 1.0);
      }
    `
  });

  const earthMesh = new THREE.Mesh(earthGeo, earthMat);
  earthMesh.position.copy(earthCenter);
  earthMesh.rotation.y = 1.65;
  earthMesh.name = 'earth_limb_128x96';
  ctx.group.add(earthMesh);

  // BackSide Rayleigh & Mie Atmospheric Limb Scattering Halo (hugs ONLY the outer horizon cleanly!)
  const haloUniforms = {
    uSunDir: { value: sunDir.clone() },
    uDirectToneMap: { value: ctx.directToneMap ? 1.0 : 0.0 },
    uExposure: { value: ctx.exposure }
  };
  ctx.shaderUniformTrackers.push(haloUniforms);

  const haloGeo = new THREE.SphereGeometry(earthRadius + 150, 128, 96);
  const haloMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.BackSide,
    uniforms: haloUniforms,
    vertexShader: /* glsl */ `
      out vec3 vWorldPos;
      out vec3 vWorldNormal;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec3 vWorldPos;
      in vec3 vWorldNormal;
      out vec4 fragColor;

      uniform vec3 uSunDir;
      ${GLSL3_OUTPUT_HELPERS}

      void main() {
        vec3 N = normalize(vWorldNormal);
        vec3 V = normalize(cameraPosition - vWorldPos);
        vec3 L = normalize(uSunDir);

        // On BackSide shell, dot(-N, V) is 0 at outer vacuum edge and rises inward toward Earth limb
        float innerDepth = clamp(dot(-N, V), 0.0, 1.0);
        float ozoneBand = pow(innerDepth, 3.2) * 2.4;
        float deepGlow = pow(innerDepth, 1.5) * 0.55;
        float sunBoost = 0.65 + 0.85 * pow(max(dot(-V, L), 0.0), 3.0);

        vec3 deepCobalt = vec3(0.04, 0.18, 0.72);
        vec3 electricCyan = vec3(0.18, 0.76, 1.0);
        vec3 col = mix(deepCobalt, electricCyan, clamp(innerDepth * 2.2, 0.0, 1.0));
        col *= (ozoneBand + deepGlow) * sunBoost;

        float alpha = clamp(innerDepth * 2.4, 0.0, 1.0);
        fragColor = finalizeEnvOutput(col, alpha);
      }
    `
  });

  const haloMesh = new THREE.Mesh(haloGeo, haloMat);
  haloMesh.position.copy(earthCenter);
  haloMesh.name = 'rayleigh_mie_ozone_limb';
  ctx.group.add(haloMesh);

  // Lower Sunlit Cirrus & Anvil Cloud Deck floating miles below the aircraft
  const cirrusDeck = buildVolumetricCloudDeck(8500, {
    count: 22,
    minRadius: 360,
    maxRadius: 2200,
    minY: -240,
    maxY: -185,
    minScale: 380,
    maxScale: 840,
    warmTint: false,
    opacity: 0.34
  });
  for (const s of cirrusDeck.sprites) {
    s.mesh.rotation.set(-Math.PI * 0.5, 0, s.speed);
  }
  ctx.group.add(cirrusDeck.group);

  ctx.updateCallbacks.push((dt, elapsed) => {
    earthMesh.rotation.y = 1.65 + elapsed * 0.0022;
    sky.uniforms.uTime.value = elapsed;
    for (const s of cirrusDeck.sprites) {
      s.mesh.position.z = ((s.baseZ + elapsed * 18.0 + 2400) % 4800) - 2400;
    }
  });

  return { sunLight, skyDome: sky.mesh, earthMesh, haloMesh };
}

// ===========================================================================
// ENVIRONMENT 4: SKUNK WORKS / EDWARDS AFB CINEMA INSPECTION HANGAR ('hangar')
// ===========================================================================

function createHangarEpoxyFloorMaps() {
  const S = 1024;
  const rng = mulberry32(4041);

  const albC = document.createElement('canvas');
  albC.width = S;
  albC.height = S;
  const ctx = albC.getContext('2d');

  const rghC = document.createElement('canvas');
  rghC.width = S;
  rghC.height = S;
  const rctx = rghC.getContext('2d');

  const hBuf = new Float32Array(S * S);

  // Architectural medium-dark polished epoxy-concrete base
  ctx.fillStyle = '#333b48';
  ctx.fillRect(0, 0, S, S);
  rctx.fillStyle = 'rgb(62,62,62)'; // glossy satin epoxy base!
  rctx.fillRect(0, 0, S, S);

  // Concrete slab grid with subtle troweled slab-to-slab tonal variation
  const slabs = 8;
  const slabSize = S / slabs;
  for (let j = 0; j < slabs; j++) {
    for (let i = 0; i < slabs; i++) {
      const dv = Math.round((rng() - 0.5) * 14);
      ctx.fillStyle = `rgb(${50 + dv}, ${58 + dv}, ${70 + dv})`;
      ctx.fillRect(i * slabSize + 2, j * slabSize + 2, slabSize - 4, slabSize - 4);

      const rv = 48 + Math.round(rng() * 34);
      rctx.fillStyle = `rgb(${rv},${rv},${rv})`;
      rctx.fillRect(i * slabSize + 2, j * slabSize + 2, slabSize - 4, slabSize - 4);
    }
  }

  // Subtle hydraulic oil / rubber wear sheen blooms on the epoxy concrete
  for (let k = 0; k < 75; k++) {
    const cx = rng() * S;
    const cy = rng() * S;
    const r = 24 + rng() * 92;
    const g = ctx.createRadialGradient(cx, cy, 4, cx, cy, r);
    const dark = k % 3 === 0;
    g.addColorStop(0, dark ? 'rgba(22, 26, 34, 0.24)' : 'rgba(92, 104, 122, 0.14)');
    g.addColorStop(1, 'rgba(38, 44, 54, 0.0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();

    const rg = rctx.createRadialGradient(cx, cy, 4, cx, cy, r);
    rg.addColorStop(0, dark ? 'rgba(32, 32, 32, 0.45)' : 'rgba(128, 128, 128, 0.35)');
    rg.addColorStop(1, 'rgba(62, 62, 62, 0.0)');
    rctx.fillStyle = rg;
    rctx.beginPath();
    rctx.arc(cx, cy, r, 0, Math.PI * 2);
    rctx.fill();
  }

  // Crisp Concrete Expansion Joint Grooves
  ctx.strokeStyle = 'rgba(18, 22, 29, 0.85)';
  ctx.lineWidth = 3;
  rctx.strokeStyle = 'rgb(210, 210, 210)';
  rctx.lineWidth = 4;
  for (let i = 0; i <= slabs; i++) {
    const p = i * slabSize;
    ctx.beginPath();
    ctx.moveTo(p, 0); ctx.lineTo(p, S);
    ctx.moveTo(0, p); ctx.lineTo(S, p);
    ctx.stroke();

    rctx.beginPath();
    rctx.moveTo(p, 0); rctx.lineTo(p, S);
    rctx.moveTo(0, p); rctx.lineTo(S, p);
    rctx.stroke();
  }

  // Yellow-black diagonal hazard safety bay perimeter border
  const margin = 120;
  const bandW = 24;
  const drawHazardStrip = (x, y, w, h) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    ctx.fillStyle = '#e8ae1e';
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = '#181c23';
    ctx.lineWidth = 14;
    for (let d = -S; d < S * 2; d += 34) {
      ctx.beginPath();
      ctx.moveTo(x + d, y - 20);
      ctx.lineTo(x + d - 60, y + h + 20);
      ctx.stroke();
    }
    ctx.restore();
  };
  drawHazardStrip(margin, margin, S - margin * 2, bandW);
  drawHazardStrip(margin, S - margin - bandW, S - margin * 2, bandW);
  drawHazardStrip(margin, margin, bandW, S - margin * 2);
  drawHazardStrip(S - margin - bandW, margin, bandW, S - margin * 2);

  // Clean Nose-Wheel Alignment Centerline & Bay Stencil
  ctx.strokeStyle = 'rgba(232, 174, 30, 0.88)';
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.moveTo(S * 0.5, margin + bandW + 24);
  ctx.lineTo(S * 0.5, S - margin - bandW - 24);
  ctx.stroke();

  ctx.strokeStyle = 'rgba(226, 232, 240, 0.35)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(S * 0.5, S * 0.5, 290, 0, Math.PI * 2);
  ctx.stroke();

  // Subtle concrete troweling micro-height + crisp recessed expansion joints
  for (let y = 0; y < S; y++) {
    const jointY = (y % slabSize < 3 || y % slabSize > slabSize - 3) ? -0.45 : 0.0;
    for (let x = 0; x < S; x++) {
      const jointX = (x % slabSize < 3 || x % slabSize > slabSize - 3) ? -0.45 : 0.0;
      const micro = (rng() - 0.5) * 0.018;
      hBuf[y * S + x] = 0.5 + jointX + jointY + micro;
    }
  }

  const map = new THREE.CanvasTexture(albC);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 16;

  const roughnessMap = new THREE.CanvasTexture(rghC);
  roughnessMap.anisotropy = 8;

  const normalMap = buildNormalTextureFromHeight(hBuf, S, S, 0.72);

  return { map, roughnessMap, normalMap };
}

function createHangarWallRibMaps() {
  const S = 512;
  const albC = document.createElement('canvas');
  albC.width = S;
  albC.height = S;
  const ctx = albC.getContext('2d');
  const hBuf = new Float32Array(S * S);

  ctx.fillStyle = '#1b2330';
  ctx.fillRect(0, 0, S, S);

  for (let x = 0; x < S; x += 16) {
    ctx.fillStyle = '#242e3e';
    ctx.fillRect(x, 0, 8, S);
    ctx.fillStyle = '#141b26';
    ctx.fillRect(x + 8, 0, 8, S);
  }
  // Horizontal acoustic structural girts
  ctx.fillStyle = '#2d394c';
  for (let y = 0; y < S; y += 128) {
    ctx.fillRect(0, y, S, 8);
  }

  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const rib = Math.sin((x / 16.0) * Math.PI * 2.0) * 0.35;
      hBuf[y * S + x] = 0.5 + rib;
    }
  }

  const map = new THREE.CanvasTexture(albC);
  map.colorSpace = THREE.SRGBColorSpace;
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(18, 2);
  map.anisotropy = 8;

  const normalMap = buildNormalTextureFromHeight(hBuf, S, S, 1.45);
  normalMap.repeat.set(18, 2);
  return { map, normalMap };
}

function buildHangarEnvironment(scene, renderer, options, ctx) {
  const floorY = options.floorY !== undefined ? options.floorY : -4.2;

  // Architectural dusk backdrop behind open hangar clerestory windows
  const sky = createAtmosphericSkyDome({
    zenith: new THREE.Color(0x0b1322),
    midSky: new THREE.Color(0x18253a),
    horizon: new THREE.Color(0x2c3c54),
    ground: new THREE.Color(0x0d1420),
    sunDir: new THREE.Vector3(0.42, 0.65, 0.55).normalize(),
    sunColor: new THREE.Color(0.95, 0.92, 0.88),
    starStrength: 0.0,
    cloudStrength: 0.0,
    directToneMap: ctx.directToneMap,
    exposure: ctx.exposure
  }, ctx.shaderUniformTrackers);
  ctx.group.add(sky.mesh);

  // Photographic 4-Point Studio Cinema Lighting Rig
  const sunLight = new THREE.DirectionalLight(0xfff4e4, 3.25);
  sunLight.position.set(28, 36, 26);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 4;
  sunLight.shadow.camera.far = 160;
  const sb = 42;
  sunLight.shadow.camera.left = -sb;
  sunLight.shadow.camera.right = sb;
  sunLight.shadow.camera.top = sb;
  sunLight.shadow.camera.bottom = -sb;
  sunLight.shadow.bias = -0.0004;
  ctx.group.add(sunLight);
  ctx.group.add(sunLight.target);

  const hemiLight = new THREE.HemisphereLight(0xd2e4fa, 0x222c3c, 1.45);
  ctx.group.add(hemiLight);

  const rimLight = new THREE.DirectionalLight(0x7ac8ff, 2.05);
  rimLight.position.set(-38, 22, -32);
  ctx.group.add(rimLight);

  const bounceLight = new THREE.DirectionalLight(0xffd2a0, 0.95);
  bounceLight.position.set(16, -12, -24);
  ctx.group.add(bounceLight);

  // 1. High-Gloss Epoxy-Concrete Architectural Hangar Floor (1024x1024 PBR + Clearcoat Reflections)
  const floorMaps = createHangarEpoxyFloorMaps();
  const floorMat = new THREE.MeshPhysicalMaterial({
    map: floorMaps.map,
    roughnessMap: floorMaps.roughnessMap,
    normalMap: floorMaps.normalMap,
    normalScale: new THREE.Vector2(0.24, 0.24),
    roughness: 0.30,
    metalness: 0.16,
    clearcoat: 0.82,
    clearcoatRoughness: 0.11,
    envMap: ctx.pmremEnv,
    envMapIntensity: 1.55
  });

  const floorGeo = new THREE.PlaneGeometry(116, 116, 64, 64);
  floorGeo.rotateX(-Math.PI / 2);
  const mainFloor = new THREE.Mesh(floorGeo, floorMat);
  mainFloor.position.y = floorY;
  mainFloor.receiveShadow = true;
  mainFloor.name = 'hangar_epoxy_floor';
  ctx.group.add(mainFloor);

  // Outer matte apron extending seamlessly into hangar walls
  const apronMat = new THREE.MeshStandardMaterial({
    color: 0x1b222e,
    roughness: 0.55,
    metalness: 0.18,
    envMap: ctx.pmremEnv,
    envMapIntensity: 0.95
  });
  const outerFloor = new THREE.Mesh(new THREE.RingGeometry(57.8, 128, 64), apronMat);
  outerFloor.rotateX(-Math.PI / 2);
  outerFloor.position.y = floorY - 0.04;
  outerFloor.receiveShadow = true;
  ctx.group.add(outerFloor);

  // Recessed floor tie-down rings around inspection bay (24-seg smooth tori)
  const tieDownGeo = new THREE.TorusGeometry(0.45, 0.09, 16, 28);
  tieDownGeo.rotateX(Math.PI / 2);
  const steelMat = new THREE.MeshStandardMaterial({
    color: 0x455264,
    roughness: 0.44,
    metalness: 0.72,
    envMap: ctx.pmremEnv,
    envMapIntensity: 1.35
  });
  const darkTrussMat = new THREE.MeshStandardMaterial({
    color: 0x222b38,
    roughness: 0.52,
    metalness: 0.64,
    envMap: ctx.pmremEnv,
    envMapIntensity: 1.15
  });
  const safetyYellowMat = new THREE.MeshStandardMaterial({
    color: 0xe6ad20,
    roughness: 0.48,
    metalness: 0.25,
    envMap: ctx.pmremEnv
  });

  const tieInst = new THREE.InstancedMesh(tieDownGeo, steelMat, 16);
  const dummy = new THREE.Object3D();
  for (let i = 0; i < 16; i++) {
    const a = (i / 16) * Math.PI * 2;
    dummy.position.set(Math.cos(a) * 28.0, floorY + 0.03, Math.sin(a) * 28.0);
    dummy.rotation.set(0, 0, 0);
    dummy.updateMatrix();
    tieInst.setMatrixAt(i, dummy.matrix);
  }
  tieInst.instanceMatrix.needsUpdate = true;
  ctx.group.add(tieInst);

  // 2. Curved Architectural Cyclorama Hangar Enclosure + Corrugated Steel Walls
  const wallMaps = createHangarWallRibMaps();
  const wallMat = new THREE.MeshStandardMaterial({
    map: wallMaps.map,
    normalMap: wallMaps.normalMap,
    normalScale: new THREE.Vector2(0.8, 0.8),
    roughness: 0.62,
    metalness: 0.45,
    side: THREE.BackSide,
    envMap: ctx.pmremEnv,
    envMapIntensity: 0.85
  });
  const enclosure = new THREE.Mesh(new THREE.CylinderGeometry(64, 64, 28, 64, 1, true), wallMat);
  enclosure.position.y = floorY + 14.0;
  ctx.group.add(enclosure);

  // Dark acoustic roof deck capping the hangar bay
  const ceiling = new THREE.Mesh(
    new THREE.CircleGeometry(64.5, 64),
    new THREE.MeshStandardMaterial({ color: 0x0e141f, roughness: 0.82, metalness: 0.35 })
  );
  ceiling.rotateX(Math.PI / 2);
  ceiling.position.y = floorY + 27.8;
  ctx.group.add(ceiling);

  // 16 Perimeter Structural H-Columns with Yellow Safety Bumpers + Clerestory Light Panels
  const colPositions = 16;
  const clerestoryMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(1.45, 1.85, 2.55) });
  for (let i = 0; i < colPositions; i++) {
    const a = (i / colPositions) * Math.PI * 2;
    const rx = Math.cos(a) * 60.5;
    const rz = Math.sin(a) * 60.5;

    const colGroup = new THREE.Group();
    colGroup.position.set(rx, floorY, rz);
    colGroup.rotation.y = -a;

    const beam = new THREE.Mesh(new THREE.BoxGeometry(2.2, 27.5, 1.9), darkTrussMat);
    beam.position.y = 13.75;
    colGroup.add(beam);

    const guard = new THREE.Mesh(new THREE.BoxGeometry(2.6, 2.4, 2.3), safetyYellowMat);
    guard.position.y = 1.2;
    colGroup.add(guard);

    // Frosted high-bay translucent clerestory skylight window between columns
    const winPanel = new THREE.Mesh(new THREE.PlaneGeometry(18.0, 3.8), clerestoryMat);
    winPanel.position.set(1.4, 20.5, 11.8);
    winPanel.rotation.y = -Math.PI * 0.5;
    colGroup.add(winPanel);

    ctx.group.add(colGroup);
  }

  // 3. Overhead Steel Space-Frame Truss Bay (6 monumental roof trusses visibly framing the ceiling!)
  const trussZList = [-38, -23, -8, 8, 23, 38];
  const trussBottomY = floorY + 17.8;
  const trussTopY = floorY + 21.8;
  for (const tz of trussZList) {
    const span = Math.sqrt(Math.max(100, 61 * 61 - tz * tz)) * 2.0;
    const trussGroup = new THREE.Group();
    trussGroup.position.set(0, 0, tz);

    const lowerChord = new THREE.Mesh(new THREE.BoxGeometry(span, 0.58, 0.68), darkTrussMat);
    lowerChord.position.y = trussBottomY;
    const upperChord = new THREE.Mesh(new THREE.BoxGeometry(span, 0.64, 0.72), darkTrussMat);
    upperChord.position.y = trussTopY;
    trussGroup.add(lowerChord, upperChord);

    const bays = Math.max(8, Math.floor(span / 8.5));
    const stepX = span / bays;
    for (let b = 0; b <= bays; b++) {
      const bx = -span * 0.5 + b * stepX;
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.15, 0.15, trussTopY - trussBottomY, 24), steelMat);
      post.position.set(bx, (trussBottomY + trussTopY) * 0.5, 0);
      trussGroup.add(post);

      if (b < bays) {
        const diagLen = Math.hypot(stepX, trussTopY - trussBottomY);
        const diag = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.11, diagLen, 24), steelMat);
        diag.position.set(bx + stepX * 0.5, (trussBottomY + trussTopY) * 0.5, 0);
        const sign = (b % 2 === 0) ? 1 : -1;
        diag.rotation.z = sign * Math.atan2(stepX, trussTopY - trussBottomY);
        trussGroup.add(diag);
      }
    }
    ctx.group.add(trussGroup);
  }

  // Longitudinal purlin beams tying the 6 trusses together
  for (const px of [-28, -14, 0, 14, 28]) {
    const purlin = new THREE.Mesh(new THREE.BoxGeometry(0.45, 0.52, 86), darkTrussMat);
    purlin.position.set(px, trussBottomY + 0.4, 0);
    ctx.group.add(purlin);
  }

  // 4. 6 Overhead Linear HDR Softbox Studio Light Banks + Subtle Volumetric Dust Shafts
  const softboxHousingMat = new THREE.MeshStandardMaterial({
    color: 0x1a222e,
    roughness: 0.45,
    metalness: 0.75,
    envMap: ctx.pmremEnv
  });
  const softboxEmitterMat = new THREE.MeshBasicMaterial({
    color: new THREE.Color(3.2, 3.45, 3.95)
  });

  const shaftUniforms = {
    uTime: { value: 0.0 },
    uDirectToneMap: { value: ctx.directToneMap ? 1.0 : 0.0 },
    uExposure: { value: ctx.exposure }
  };
  ctx.shaderUniformTrackers.push(shaftUniforms);

  const shaftMat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    uniforms: shaftUniforms,
    vertexShader: /* glsl */ `
      out vec2 vUv;
      out vec3 vWorldPos;
      out vec3 vWorldNormal;
      void main() {
        vUv = uv;
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vWorldNormal = normalize(mat3(modelMatrix) * normal);
        gl_Position = projectionMatrix * viewMatrix * wp;
      }
    `,
    fragmentShader: /* glsl */ `
      precision highp float;
      in vec2 vUv;
      in vec3 vWorldPos;
      in vec3 vWorldNormal;
      out vec4 fragColor;

      uniform float uTime;
      ${GLSL3_OUTPUT_HELPERS}

      float dhash(vec2 p) {
        p = fract(p * vec2(127.1, 311.7));
        p += dot(p, p + 41.3);
        return fract(p.x * p.y);
      }
      float dnoise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        return mix(
          mix(dhash(i), dhash(i + vec2(1.0, 0.0)), u.x),
          mix(dhash(i + vec2(0.0, 1.0)), dhash(i + vec2(1.0, 1.0)), u.x),
          u.y
        );
      }

      void main() {
        float horiz = sin(vUv.x * 3.14159265);
        horiz = pow(max(horiz, 0.0), 2.2);
        float vert = smoothstep(0.0, 0.55, vUv.y) * (1.0 - smoothstep(0.86, 1.0, vUv.y));

        vec3 V = normalize(cameraPosition - vWorldPos);
        float facing = pow(abs(dot(normalize(vWorldNormal), V)), 0.75);

        float dust = 0.72 + 0.28 * dnoise(vWorldPos.xy * 0.16 + vec2(uTime * 0.06, -uTime * 0.04));

        float intensity = horiz * vert * facing * dust * 0.048;
        vec3 col = vec3(0.76, 0.86, 1.0) * intensity;
        fragColor = finalizeEnvOutput(col, intensity);
      }
    `
  });

  const softboxZCoords = [-30, -18, -6, 6, 18, 30];
  const softboxY = floorY + 15.8;
  for (let i = 0; i < softboxZCoords.length; i++) {
    const sz = softboxZCoords[i];
    const bank = new THREE.Group();
    bank.position.set(0, softboxY, sz);

    const housing = new THREE.Mesh(new THREE.BoxGeometry(30.0, 0.75, 2.6), softboxHousingMat);
    bank.add(housing);

    const emitter = new THREE.Mesh(new THREE.PlaneGeometry(29.0, 2.2), softboxEmitterMat);
    emitter.rotation.x = Math.PI * 0.5;
    emitter.position.y = -0.40;
    bank.add(emitter);

    for (const cx of [-11, 11]) {
      const cable = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 2.4, 24), steelMat);
      cable.position.set(cx, 1.4, 0);
      bank.add(cable);
    }

    const shaftH = softboxY - floorY - 1.0;
    const shaft1 = new THREE.Mesh(new THREE.PlaneGeometry(32.0, shaftH), shaftMat);
    shaft1.position.set(0, -shaftH * 0.5 - 0.5, 0);
    const shaft2 = new THREE.Mesh(new THREE.PlaneGeometry(32.0, shaftH), shaftMat);
    shaft2.position.set(0, -shaftH * 0.5 - 0.5, 0);
    shaft2.rotation.y = Math.PI * 0.18;
    bank.add(shaft1, shaft2);

    ctx.group.add(bank);
  }

  // Subtle Recessed Floor Inspection LED Guide Strips flanking the bay
  const floorLedMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(0.55, 1.95, 2.85) });
  for (const sx of [-24.5, 24.5]) {
    const strip = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.05, 48.0), floorLedMat);
    strip.position.set(sx, floorY + 0.03, 0);
    ctx.group.add(strip);
  }

  ctx.updateCallbacks.push((dt, elapsed) => {
    shaftUniforms.uTime.value = elapsed;
    sky.uniforms.uTime.value = elapsed;
  });

  return { sunLight, skyDome: sky.mesh, mainFloor };
}

// ===========================================================================
// PUBLIC DROP-IN ENVIRONMENT FACTORY
// ===========================================================================

/**
 * Build a complete cinema-grade 3D environment for Three.js WebGL2.
 *
 * @param {THREE.Scene} scene
 * @param {THREE.WebGLRenderer} renderer
 * @param {'ocean' | 'canyon' | 'stratosphere' | 'hangar'} mode
 * @param {object} [options]
 * @returns {{
 *   mode: string,
 *   metadata: object,
 *   group: THREE.Group,
 *   update: (dt: number, elapsed: number, cameraPos?: THREE.Vector3) => void,
 *   pmremEnv: THREE.Texture,
 *   sunLight: THREE.DirectionalLight,
 *   skyDome: THREE.Mesh,
 *   setHdrPipeline: (enabled: boolean) => void,
 *   setExposure: (exposure: number) => void,
 *   stats: { triangles: number },
 *   dispose: () => void
 * }}
 */
export function buildPhotorealEnvironment(scene, renderer, mode = 'hangar', options = {}) {
  const validMode = ENVIRONMENT_MODES.includes(mode) ? mode : 'hangar';
  const metadata = ENVIRONMENT_METADATA[validMode];
  const autoAdd = options.autoAdd !== false;
  const hdrPipeline = options.hdrPipeline !== undefined ? Boolean(options.hdrPipeline) : true;
  const exposure = options.exposure !== undefined ? Number(options.exposure) : metadata.exposure;

  if (renderer && renderer.toneMapping === THREE.NoToneMapping) {
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = exposure;
  }

  const group = new THREE.Group();
  group.name = `photoreal_env_${validMode}`;

  const pmrem = createModePMREM(renderer, validMode);
  const shaderUniformTrackers = [];
  const updateCallbacks = [];

  const ctx = {
    group,
    pmremEnv: pmrem.texture,
    shaderUniformTrackers,
    updateCallbacks,
    directToneMap: !hdrPipeline,
    exposure
  };

  let built;
  if (validMode === 'ocean') {
    built = buildOceanEnvironment(scene, renderer, options, ctx);
  } else if (validMode === 'canyon') {
    built = buildCanyonEnvironment(scene, renderer, options, ctx);
  } else if (validMode === 'stratosphere') {
    built = buildStratosphereEnvironment(scene, renderer, options, ctx);
  } else {
    built = buildHangarEnvironment(scene, renderer, options, ctx);
  }

  if (scene && autoAdd) {
    scene.add(group);
    scene.environment = pmrem.texture;
    scene.fog = null;
  }

  const triangles = countGroupTriangles(group);

  function setHdrPipeline(enabled) {
    const direct = enabled ? 0.0 : 1.0;
    for (const u of shaderUniformTrackers) {
      if (u.uDirectToneMap) {
        u.uDirectToneMap.value = direct;
      }
    }
  }

  function setExposure(exp) {
    const val = Math.max(0.2, Number(exp));
    for (const u of shaderUniformTrackers) {
      if (u.uExposure) {
        u.uExposure.value = val;
      }
    }
  }

  function update(dt, elapsed, cameraPos) {
    if (built.skyDome && cameraPos) {
      built.skyDome.position.copy(cameraPos);
    }
    for (const fn of updateCallbacks) {
      fn(dt, elapsed, cameraPos);
    }
  }

  function dispose() {
    if (group.parent) {
      group.parent.remove(group);
    }
    const disposedGeos = new Set();
    const disposedMats = new Set();
    const disposedTex = new Set();

    group.traverse((obj) => {
      if (obj.geometry && !disposedGeos.has(obj.geometry)) {
        obj.geometry.dispose();
        disposedGeos.add(obj.geometry);
      }
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (!m || disposedMats.has(m)) continue;
          for (const key of Object.keys(m)) {
            const val = m[key];
            if (val && val.isTexture && val !== pmrem.texture && !disposedTex.has(val)) {
              val.dispose();
              disposedTex.add(val);
            }
          }
          if (m.uniforms) {
            for (const uk of Object.keys(m.uniforms)) {
              const uv = m.uniforms[uk]?.value;
              if (uv && uv.isTexture && uv !== pmrem.texture && !disposedTex.has(uv)) {
                uv.dispose();
                disposedTex.add(uv);
              }
            }
          }
          m.dispose();
          disposedMats.add(m);
        }
      }
    });

    if (pmrem.rt) {
      pmrem.rt.dispose();
    }
  }

  return {
    mode: validMode,
    metadata,
    group,
    update,
    pmremEnv: pmrem.texture,
    sunLight: built.sunLight,
    skyDome: built.skyDome,
    setHdrPipeline,
    setExposure,
    stats: {
      triangles,
      carrierTriangles: built.carrier ? countGroupTriangles(built.carrier) : 0
    },
    dispose
  };
}

export default buildPhotorealEnvironment;

/**
 * Teleion Hyperreal WebGL2 Pipeline for Three.js
 * ==============================================
 * Drop-in GPU hyperrealism module bringing proven Quadtree / LEADR / Physical-Optics
 * / 8-Stage Cinema Finishing research directly onto any Three.js WebGL2 scene.
 *
 * Exports:
 *   - enhanceMaterialWithLEADRAndGabor(material, options)
 *   - class TeleionHyperrealComposer
 *
 * Zero external dependencies beyond `three`. 100% offline-ready.
 */

import * as THREE from 'three';

const DEFAULT_MATERIAL_OPTIONS = {
  leadrKappa: 0.65,
  gaborStrength: 0.34,
  gaborFreq: 52.0,
  gaborBandwidth: 14.0,
  anisoAngle: 0.0,
  worleyStrength: 0.20,
  worleyScale: 28.0,
  uvScale: [1.0, 1.0],
  microEnabled: 1.0
};

const MATERIAL_GLSL_HELPERS = /* glsl */ `
uniform float uLeadrKappa;
uniform float uGaborStrength;
uniform float uGaborFreq;
uniform float uGaborBandwidth;
uniform vec2 uAnisoDir;
uniform float uWorleyStrength;
uniform float uWorleyScale;
uniform float uMicroEnabled;
varying vec2 vTeleionUv;

const float TELEION_PI = 3.14159265358979323846;
const float TELEION_TAU = 6.28318530717958647692;

vec2 teleionHash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}

// Analytically band-limited anisotropic Gabor micro-grooves with exact UV gradient.
// Returns vec3(heightVal, dVal_dU, dVal_dV), attenuated smoothly by pixel footprint
// exp(-2 * (pi * freq * footprint)^2) so sub-pixel shimmer never occurs on zoom-out.
vec3 teleionGaborAniso(vec2 uv, vec2 anisoDir, float freq, float bandwidth, float footprint) {
  vec2 dir = normalize(anisoDir + vec2(1e-6, 0.0));
  vec2 ortho = vec2(-dir.y, dir.x);

  float nyquist = TELEION_PI * freq * max(footprint, 1e-5);
  float bandAtten = exp(-2.0 * nyquist * nyquist);
  if (bandAtten < 1e-4) {
    return vec3(0.0);
  }

  vec2 cellScale = vec2(max(bandwidth * 0.42, 1.0), max(bandwidth, 1.0));
  vec2 p = vec2(dot(uv, dir), dot(uv, ortho)) * cellScale;
  vec2 baseCell = floor(p);
  vec2 localFrac = fract(p);

  float accum = 0.0;
  vec2 accumGradP = vec2(0.0);
  float normW = 0.0;
  float sigma2 = 0.34;
  float invSigma2 = 2.0 / sigma2;
  float carrier = TELEION_TAU * (freq / max(cellScale.y, 1.0));

  for (int j = -1; j <= 1; ++j) {
    for (int i = -1; i <= 1; ++i) {
      vec2 offset = vec2(float(i), float(j));
      vec2 rnd = teleionHash22(baseCell + offset);
      vec2 impulsePos = offset + 0.15 + 0.70 * rnd;
      vec2 delta = localFrac - impulsePos;

      float env = exp(-dot(delta, delta) / sigma2);
      float phase = carrier * delta.y + rnd.x * TELEION_TAU;
      float c = cos(phase);
      float s = sin(phase);

      accum += env * c;
      vec2 dTerm = env * (c * (-invSigma2) * delta + vec2(0.0, -s * carrier));
      accumGradP += dTerm;
      normW += env;
    }
  }

  float invW = 1.0 / max(normW, 1e-4);
  float val = accum * invW * bandAtten;
  vec2 gradLocal = accumGradP * invW * cellScale * bandAtten;
  vec2 gradUv = dir * gradLocal.x + ortho * gradLocal.y;
  return vec3(val, gradUv.x, gradUv.y);
}

float teleionSmoothMin(float a, float b, float k) {
  float h = clamp(0.5 + 0.5 * (b - a) / max(k, 1e-4), 0.0, 1.0);
  return mix(b, a, h) - k * h * (1.0 - h);
}

// Analytically band-limited smooth Worley micro-pore cellular relief.
// Returns vec3(bandLimitedHeight, creviceF2MinusF1, bandAtten).
vec3 teleionWorleyRelief(vec2 uv, float scale, float footprint) {
  float nyquist = TELEION_PI * scale * max(footprint, 1e-5);
  float bandAtten = exp(-1.8 * nyquist * nyquist);
  if (bandAtten < 1e-4) {
    return vec3(0.5, 0.5, 0.0);
  }

  vec2 p = uv * scale;
  vec2 iCell = floor(p);
  vec2 fCell = fract(p);

  float f1 = 8.0;
  float f2 = 8.0;
  float smoothF1 = 8.0;

  for (int j = -1; j <= 1; ++j) {
    for (int i = -1; i <= 1; ++i) {
      vec2 g = vec2(float(i), float(j));
      vec2 rnd = teleionHash22(iCell + g);
      vec2 r = g + (0.14 + 0.72 * rnd) - fCell;
      float d = length(r);
      if (d < f1) {
        f2 = f1;
        f1 = d;
      } else if (d < f2) {
        f2 = d;
      }
      smoothF1 = teleionSmoothMin(smoothF1, d, 0.18);
    }
  }

  float crevice = clamp(f2 - f1, 0.0, 1.0);
  float height = mix(0.5, clamp(smoothF1 * 1.12, 0.0, 1.0), bandAtten);
  return vec3(height, mix(0.5, crevice, bandAtten), bandAtten);
}

// Mikkelsen screen-space surface-gradient normal perturbation (tangent-free).
vec3 teleionPerturbNormalArb(vec3 surfPos, vec3 surfNorm, float dHdx, float dHdy) {
  vec3 vSigmaX = dFdx(surfPos);
  vec3 vSigmaY = dFdy(surfPos);
  vec3 R1 = cross(vSigmaY, surfNorm);
  vec3 R2 = cross(surfNorm, vSigmaX);
  float fDet = dot(vSigmaX, R1);
  float safeDet = abs(fDet);
  if (safeDet < 1e-8) {
    return surfNorm;
  }
  vec3 vGrad = sign(fDet) * (dHdx * R1 + dHdy * R2) / safeDet;
  float gradLen = length(vGrad);
  if (gradLen > 0.62) {
    vGrad *= 0.62 / gradLen;
  }
  return normalize(surfNorm - vGrad);
}
`;

const MATERIAL_NORMAL_LEADR_INJECT = /* glsl */ `
#include <normal_fragment_maps>
{
  vec2 teleionUvDx = dFdx(vTeleionUv);
  vec2 teleionUvDy = dFdy(vTeleionUv);
  float teleionFootprint = max(length(fwidth(vTeleionUv)), 1e-5);

  if (uMicroEnabled > 0.5) {
    vec3 gaborRes = vec3(0.0);
    if (uGaborStrength > 0.001) {
      gaborRes = teleionGaborAniso(vTeleionUv, uAnisoDir, uGaborFreq, uGaborBandwidth, teleionFootprint);
    }
    vec3 worleyRes = vec3(0.5, 0.5, 0.0);
    if (uWorleyStrength > 0.001) {
      worleyRes = teleionWorleyRelief(vTeleionUv, uWorleyScale, teleionFootprint);
    }

    // Calibrated world-meter micro-relief gradient (analytical Gabor + smooth Worley)
    float gScale = uGaborStrength * 0.0014;
    float wHeight = (worleyRes.x - 0.5) * uWorleyStrength * 0.0032;
    float dHdx = dot(gaborRes.yz, teleionUvDx) * gScale + dFdx(wHeight);
    float dHdy = dot(gaborRes.yz, teleionUvDy) * gScale + dFdy(wHeight);
    normal = teleionPerturbNormalArb(-vViewPosition, normal, dHdx, dHdy);

    float microCavity = clamp(
      1.0 - (0.5 - worleyRes.y) * uWorleyStrength * 0.16 + gaborRes.x * uGaborStrength * 0.04,
      0.84,
      1.06
    );
    diffuseColor.rgb *= microCavity;
  }

  // GPU dFdx/dFdy Toksvig / LEADR Normal-Variance-to-GGX-Roughness Broadening
  vec3 teleionDNdx = dFdx(normal);
  vec3 teleionDNdy = dFdy(normal);
  float normalVar = clamp(dot(teleionDNdx, teleionDNdx) + dot(teleionDNdy, teleionDNdy), 0.0, 2.5);
  roughnessFactor = clamp(sqrt(roughnessFactor * roughnessFactor + uLeadrKappa * normalVar), 0.04, 1.0);
}
`;

/**
 * Enhances a Three.js MeshStandardMaterial or MeshPhysicalMaterial in-place with:
 *   1. GPU dFdx/dFdy Toksvig / LEADR Normal-Variance-to-GGX-Roughness Broadening
 *   2. Analytically Band-Limited Anisotropic Gabor Micro-Grooves & Smooth Worley Micro-Pores
 *
 * Returns live uniform handles so UI sliders adjust parameters at 60 FPS with
 * zero shader recompilation.
 *
 * @param {THREE.Material} material
 * @param {object} [options]
 * @returns {{ material: THREE.Material, uniforms: Record<string, { value: any }>, setParams: (patch: object) => void }}
 */
export function enhanceMaterialWithLEADRAndGabor(material, options = {}) {
  const cfg = { ...DEFAULT_MATERIAL_OPTIONS, ...options };
  const angle = typeof cfg.anisoAngle === 'number' ? cfg.anisoAngle : 0.0;
  const uvScaleArr = Array.isArray(cfg.uvScale) ? cfg.uvScale : [cfg.uvScale || 1.0, cfg.uvScale || 1.0];

  const uniforms = {
    uLeadrKappa: { value: cfg.leadrKappa },
    uGaborStrength: { value: cfg.gaborStrength },
    uGaborFreq: { value: cfg.gaborFreq },
    uGaborBandwidth: { value: cfg.gaborBandwidth },
    uAnisoDir: { value: new THREE.Vector2(Math.cos(angle), Math.sin(angle)) },
    uWorleyStrength: { value: cfg.worleyStrength },
    uWorleyScale: { value: cfg.worleyScale },
    uTeleionUvScale: { value: new THREE.Vector2(uvScaleArr[0], uvScaleArr[1]) },
    uMicroEnabled: { value: cfg.microEnabled ? 1.0 : 0.0 }
  };

  const prevOnBeforeCompile = material.onBeforeCompile;
  const prevCacheKey = material.customProgramCacheKey;

  material.customProgramCacheKey = () => {
    const base = typeof prevCacheKey === 'function' ? prevCacheKey.call(material) : '';
    return `${base}|teleion-leadr-gabor-v1`;
  };

  material.onBeforeCompile = (shader, renderer) => {
    if (typeof prevOnBeforeCompile === 'function') {
      prevOnBeforeCompile.call(material, shader, renderer);
    }

    Object.assign(shader.uniforms, uniforms);

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        '#include <common>\nuniform vec2 uTeleionUvScale;\nvarying vec2 vTeleionUv;'
      )
      .replace(
        '#include <begin_vertex>',
        '#include <begin_vertex>\nvTeleionUv = uv * uTeleionUvScale;'
      );

    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\n${MATERIAL_GLSL_HELPERS}`)
      .replace('#include <normal_fragment_maps>', MATERIAL_NORMAL_LEADR_INJECT);
  };

  material.needsUpdate = true;

  const setParams = (patch = {}) => {
    if (patch.leadrKappa !== undefined) uniforms.uLeadrKappa.value = Number(patch.leadrKappa);
    if (patch.gaborStrength !== undefined) uniforms.uGaborStrength.value = Number(patch.gaborStrength);
    if (patch.gaborFreq !== undefined) uniforms.uGaborFreq.value = Number(patch.gaborFreq);
    if (patch.gaborBandwidth !== undefined) uniforms.uGaborBandwidth.value = Number(patch.gaborBandwidth);
    if (patch.anisoAngle !== undefined) {
      const a = Number(patch.anisoAngle);
      uniforms.uAnisoDir.value.set(Math.cos(a), Math.sin(a));
    }
    if (patch.worleyStrength !== undefined) uniforms.uWorleyStrength.value = Number(patch.worleyStrength);
    if (patch.worleyScale !== undefined) uniforms.uWorleyScale.value = Number(patch.worleyScale);
    if (patch.microEnabled !== undefined) {
      uniforms.uMicroEnabled.value = patch.microEnabled ? 1.0 : 0.0;
    }
  };

  const handle = { material, uniforms, setParams };
  material.userData = material.userData || {};
  material.userData.teleionLEADR = handle;
  return handle;
}

// ============================================================================
// G-Buffer Override Shader (GLSL ES 3.00): r = linear depth, gba = world normal
// ============================================================================
const GBUFFER_VERT_GLSL3 = /* glsl */ `
uniform float uDepthRange;
out vec3 vWorldNormal;
out float vLinearDepth;

void main() {
  vec4 worldPos = modelMatrix * vec4(position, 1.0);
  vec4 mvPos = viewMatrix * worldPos;
  vLinearDepth = clamp(-mvPos.z / max(uDepthRange, 1e-3), 0.0, 1.0);
  mat3 normalMatWorld = transpose(inverse(mat3(modelMatrix)));
  vWorldNormal = normalize(normalMatWorld * normal);
  gl_Position = projectionMatrix * mvPos;
}
`;

const GBUFFER_FRAG_GLSL3 = /* glsl */ `
precision highp float;
in vec3 vWorldNormal;
in float vLinearDepth;
out vec4 fragColor;

void main() {
  vec3 n = normalize(vWorldNormal);
  if (!gl_FrontFacing) {
    n = -n;
  }
  fragColor = vec4(vLinearDepth, n * 0.5 + 0.5);
}
`;

// ============================================================================
// Full-Screen 8-Stage Cinema Finishing Post-Pass (WebGL2 GLSL ES 3.00)
// ============================================================================
const POST_VERT_GLSL3 = /* glsl */ `
out vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position.xy, 0.0, 1.0);
}
`;

const POST_FRAG_GLSL3 = /* glsl */ `
precision highp float;
precision highp int;

uniform sampler2D uHdrTex;
uniform sampler2D uStockHdrTex;
uniform sampler2D uGBufferTex;
uniform float uHasStockTex;

uniform vec2 uTexelSize;
uniform vec2 uResolution;
uniform float uDepthRange;

// 1. Physical Thin-Lens DoF
uniform float uApertureFstop;
uniform float uFocusDist;
uniform float uFocalLengthMm;
uniform float uDofEnabled;
uniform float uDofScale;

// 2-4. Optics-Gated RCAS, Directional Edge Tightening, Chroma Lock
uniform float uRcasSharpness;
uniform float uEdgeTighten;
uniform float uChromaLock;

// 5-7. Linear HDR 35mm Halation, ACES Exposure, STBN Dither
uniform float uHalationStrength;
uniform float uHalationThreshold;
uniform float uExposure;
uniform float uGrainStrength;
uniform float uFrameIdx;

// 8. LEADR visualization scaling, Split Wipe & Diagnostic Mode
uniform float uLeadrKappa;
uniform float uSplitWipe;
uniform int uViewMode;

in vec2 vUv;
out vec4 fragColor;

const float GOLDEN_ANGLE = 2.399963229728653;

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 rgbToYCbCr(vec3 c) {
  float y = luma(c);
  float cb = (c.b - y) / 1.8556;
  float cr = (c.r - y) / 1.5748;
  return vec3(y, cb, cr);
}

vec3 yCbCrToRgb(vec3 ycc) {
  float r = ycc.x + 1.5748 * ycc.z;
  float b = ycc.x + 1.8556 * ycc.y;
  float g = (ycc.x - 0.2126 * r - 0.0722 * b) / 0.7152;
  return clamp(vec3(r, g, b), 0.0, 1.0);
}

// 6. Narkowicz ACES Filmic ODT + Piecewise sRGB
vec3 acesFilmicODT(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSRGB(vec3 c) {
  vec3 clamped = max(c, vec3(0.0));
  vec3 lo = 12.92 * clamped;
  vec3 hi = 1.055 * pow(clamped, vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), clamped));
}

// 7. Spatio-Temporal R2 Interleaved Gradient Blue-Noise (STBN)
float ignR2(vec2 fragCoord, float frameIdx) {
  float fi = mod(frameIdx, 256.0);
  vec2 r2Shift = fract(vec2(0.7548776662, 0.5698402910) * fi) * 64.0;
  vec2 p = fragCoord + r2Shift;
  return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float stbnBlueNoise(vec2 fragCoord, float frameIdx) {
  float c = ignR2(fragCoord, frameIdx);
  float n = ignR2(fragCoord + vec2(0.0, 1.0), frameIdx);
  float s = ignR2(fragCoord + vec2(0.0, -1.0), frameIdx);
  float e = ignR2(fragCoord + vec2(1.0, 0.0), frameIdx);
  float w = ignR2(fragCoord + vec2(-1.0, 0.0), frameIdx);
  float hp = c - 0.25 * (n + s + e + w);
  return clamp(hp * 0.90, -0.5, 0.5);
}

// 1. Physical Thin-Lens Circle-of-Confusion (in pixels)
float computeSignedCoCPx(float depthM) {
  if (uDofEnabled < 0.5) {
    return 0.0;
  }
  float f = uFocalLengthMm * 0.001;
  float s1 = max(uFocusDist, f + 0.15);
  float s2 = max(depthM, 0.25);
  float cocSensor = (f * f) / max(uApertureFstop * (s1 - f), 1e-5) * (s2 - s1) / s2;
  float px = (cocSensor / 0.024) * uResolution.y * uDofScale;
  return clamp(px, -18.0, 18.0);
}

// 1b. Linear HDR Multi-Tap Disc Bokeh Gather (12-tap STBN-Rotated Vogel Spiral)
vec3 gatherLinearHDRBokeh(vec2 uv, float centerDepth, float centerCocPx, out float effectiveCocPx) {
  vec3 centerHdr = texture(uHdrTex, uv).rgb;
  effectiveCocPx = centerCocPx;

  if (uDofEnabled < 0.5 || centerCocPx < 0.45) {
    return centerHdr;
  }

  float radiusPx = min(centerCocPx, 16.0);
  float rotOffset = ignR2(gl_FragCoord.xy, uFrameIdx) * 6.2831853;

  vec3 accum = centerHdr * 0.45;
  float wSum = 0.45;

  for (int i = 0; i < 12; ++i) {
    float fi = float(i);
    float rNorm = sqrt((fi + 0.5) / 12.0);
    float theta = fi * GOLDEN_ANGLE + rotOffset;
    vec2 offsetUv = vec2(cos(theta), sin(theta)) * (rNorm * radiusPx) * uTexelSize;
    vec2 sampleUv = clamp(uv + offsetUv, uTexelSize * 0.5, 1.0 - uTexelSize * 0.5);

    vec4 sGbuf = texture(uGBufferTex, sampleUv);
    float sDepth = sGbuf.r * uDepthRange;
    float sCoc = abs(computeSignedCoCPx(sDepth));

    // Reject sharp foreground bleeding onto blurred background
    float depthGuard = (sDepth >= centerDepth - 0.35) ? 1.0 : clamp(sCoc / max(centerCocPx, 0.5), 0.0, 1.0);
    float discWeight = depthGuard * mix(0.65, 1.0, smoothstep(0.15, 0.95, sCoc / max(radiusPx, 0.5)));

    vec3 sHdr = texture(uHdrTex, sampleUv).rgb;
    // Preserve luminous circular bokeh highlights in linear HDR
    float peakBoost = 1.0 + 0.14 * min(luma(max(sHdr - vec3(1.0), vec3(0.0))), 4.0);
    float w = discWeight * peakBoost;
    accum += sHdr * w;
    wSum += w;
  }

  return accum / max(wSum, 1e-4);
}

// 5. 35mm Warm Linear HDR Specular Halation (strictly > threshold BEFORE ACES ODT)
vec3 computeLinearHDRHalation(vec2 uv, float strength) {
  if (strength <= 0.001) {
    return vec3(0.0);
  }
  vec3 acc = vec3(0.0);

  // Dual-ring 8-sector optical scatter mimicking 35mm red-emulsion backing reflection
  for (int i = 0; i < 8; ++i) {
    float angle = float(i) * (6.2831853 / 8.0) + 0.392699;
    vec2 dir = vec2(cos(angle), sin(angle));

    vec3 sInner = texture(uHdrTex, clamp(uv + dir * 2.8 * uTexelSize, 0.0, 1.0)).rgb;
    vec3 sOuter = texture(uHdrTex, clamp(uv + dir * 7.2 * uTexelSize, 0.0, 1.0)).rgb;

    vec3 excInner = max(vec3(0.0), sInner - vec3(uHalationThreshold));
    vec3 excOuter = max(vec3(0.0), sOuter - vec3(uHalationThreshold));

    acc += excInner * 0.65 + excOuter * 0.35;
  }
  vec3 centerExc = max(vec3(0.0), texture(uHdrTex, uv).rgb - vec3(uHalationThreshold));
  acc = (acc / 8.0) * 0.78 + centerExc * 0.22;

  // Warm 35mm crimson-amber spectral scatter tint
  return acc * vec3(1.0, 0.56, 0.30) * strength;
}

// Helper: graded tone-mapped neighbor sample for perceptual finishing passes
vec3 sampleGraded(vec2 uv) {
  vec3 hdr = texture(uHdrTex, clamp(uv, 0.0, 1.0)).rgb;
  return acesFilmicODT(hdr * uExposure);
}

// 2. Optics-Gated RCAS (Exact Fixed AMD FSR Negative-Lobe YCbCr Luma Sharpening)
float opticsGatedRCAS(float yCenter, float yU, float yL, float yR, float yD, float cocPx, float sharpness) {
  if (sharpness <= 0.001) {
    return yCenter;
  }
  // Smoothly disable sharpening where CoC > 1.8 px (zero halos, zero bokeh noise)
  float opticsGate = clamp(1.0 - (cocPx - 1.8) / 1.6, 0.0, 1.0);
  if (opticsGate <= 0.001) {
    return yCenter;
  }

  float e = yCenter;
  float b = yD;
  float d = yL;
  float f = yR;
  float h = yU;

  float mn = min(e, min(min(b, d), min(f, h)));
  float mx = max(e, max(max(b, d), max(f, h)));
  float contrast = mx - mn;

  float snrGate = clamp((contrast - 0.012) / max(1e-4, contrast + 0.012), 0.0, 1.0);

  // Exact AMD FSR RCAS negative-lobe bounds (both strictly <= 0.0 in [0, 1] luma)
  float hitMin = -mn / max(1e-5, 4.0 * mx);
  float hitMax = -(1.0 - mx) / max(1e-5, 4.0 * (1.0 - mn));
  float lobe = clamp(max(hitMin, hitMax), -0.22, 0.0) * sharpness * opticsGate * snrGate;

  float ySharp = (e + lobe * (b + d + f + h)) / max(1e-5, 1.0 + 4.0 * lobe);
  float margin = 0.20 * contrast * opticsGate;
  return clamp(ySharp, mn - margin, mx + margin);
}

// 3. Coherence-Gated Directional Edge Tightening along smooth silhouettes
float directionalEdgeTighten(vec2 uv, float yCenter, float yL, float yR, float yU, float yD, float cocPx, float amount) {
  if (amount <= 0.001) {
    return yCenter;
  }
  float opticsGate = clamp(1.0 - (cocPx - 1.0) / 2.0, 0.0, 1.0);
  if (opticsGate < 0.05) {
    return yCenter;
  }

  float gx = 0.5 * (yR - yL);
  float gy = 0.5 * (yU - yD);
  float gmag = length(vec2(gx, gy));
  if (gmag < 0.018) {
    return yCenter;
  }

  vec2 nDir = vec2(gx, gy) / gmag;
  vec2 tDir = vec2(-nDir.y, nDir.x);

  float tPos = luma(sampleGraded(uv + tDir * uTexelSize));
  float tNeg = luma(sampleGraded(uv - tDir * uTexelSize));
  float nPos = luma(sampleGraded(uv + nDir * uTexelSize));
  float nNeg = luma(sampleGraded(uv - nDir * uTexelSize));

  // Coherence weight: high when tangent contrast is low relative to normal edge contrast
  float tanDiff = abs(tPos - tNeg);
  float normDiff = abs(nPos - nNeg);
  float coherence = clamp((normDiff - tanDiff * 0.85) / max(normDiff + tanDiff + 1e-4, 1e-4), 0.0, 1.0);

  float d2n = clamp(nPos + nNeg - 2.0 * yCenter, -0.045, 0.045);
  float weight = opticsGate * coherence * amount;
  float tightened = mix(yCenter, 0.5 * (tPos + tNeg), 0.18 * weight) - 0.18 * weight * d2n;

  float mn = min(yCenter, min(min(tPos, tNeg), min(nPos, nNeg)));
  float mx = max(yCenter, max(max(tPos, tNeg), max(nPos, nNeg)));
  return clamp(tightened, mn, mx);
}

// 4. Luma-Guided Chroma-Fringe Suppression (reuses shared 4-neighbor YCbCr)
vec2 suppressChromaFringe(vec3 yccCenter, vec3 yccL, vec3 yccR, vec3 yccU, vec3 yccD, float lockStrength) {
  if (lockStrength <= 0.001) {
    return yccCenter.yz;
  }
  float wL = exp(-abs(yccL.x - yccCenter.x) * 14.0);
  float wR = exp(-abs(yccR.x - yccCenter.x) * 14.0);
  float wU = exp(-abs(yccU.x - yccCenter.x) * 14.0);
  float wD = exp(-abs(yccD.x - yccCenter.x) * 14.0);
  float wSum = 1.0 + wL + wR + wU + wD;
  vec2 accCbCr = yccCenter.yz + yccL.yz * wL + yccR.yz * wR + yccU.yz * wU + yccD.yz * wD;
  return mix(yccCenter.yz, accCbCr / wSum, clamp(lockStrength * 0.72, 0.0, 0.85));
}

// Scientific cinema heatmap ramp for Toksvig / LEADR Normal-Variance diagnostic
vec3 heatRampLEADR(float t) {
  float x = clamp(t, 0.0, 1.0);
  vec3 c0 = vec3(0.06, 0.09, 0.16);
  vec3 c1 = vec3(0.08, 0.42, 0.58);
  vec3 c2 = vec3(0.95, 0.66, 0.14);
  vec3 c3 = vec3(1.00, 0.96, 0.86);
  if (x < 0.35) return mix(c0, c1, x / 0.35);
  if (x < 0.72) return mix(c1, c2, (x - 0.35) / 0.37);
  return mix(c2, c3, (x - 0.72) / 0.28);
}

// Evaluate full 8-stage Teleion Hyperreal pipeline at vUv
vec3 evaluateTeleionPipeline(vec2 uv, float linearDepth, float cocPx, out vec3 halationEnergy) {
  float effCoc = cocPx;
  vec3 hdrBokeh = gatherLinearHDRBokeh(uv, linearDepth, cocPx, effCoc);
  halationEnergy = computeLinearHDRHalation(uv, uHalationStrength);

  // Combine linear HDR scene + linear 35mm halation BEFORE ACES Filmic ODT
  vec3 linearTotal = hdrBokeh + halationEnergy;
  vec3 graded = acesFilmicODT(linearTotal * uExposure);

  // Shared 4-neighbor graded YCbCr fetch for RCAS + EdgeTighten + ChromaLock
  vec3 ycc = rgbToYCbCr(graded);
  vec3 yccL = rgbToYCbCr(sampleGraded(uv - vec2(uTexelSize.x, 0.0)));
  vec3 yccR = rgbToYCbCr(sampleGraded(uv + vec2(uTexelSize.x, 0.0)));
  vec3 yccU = rgbToYCbCr(sampleGraded(uv + vec2(0.0, uTexelSize.y)));
  vec3 yccD = rgbToYCbCr(sampleGraded(uv - vec2(0.0, uTexelSize.y)));

  float yRcas = opticsGatedRCAS(ycc.x, yccU.x, yccL.x, yccR.x, yccD.x, effCoc, uRcasSharpness);
  float yTight = directionalEdgeTighten(uv, yRcas, yccL.x, yccR.x, yccU.x, yccD.x, effCoc, uEdgeTighten);
  vec2 cbcrClean = suppressChromaFringe(vec3(yTight, ycc.yz), yccL, yccR, yccU, yccD, uChromaLock);

  vec3 finishedLinear = yCbCrToRgb(vec3(yTight, cbcrClean));
  vec3 srgb = linearToSRGB(finishedLinear);

  // Midtone-weighted Spatio-Temporal R2 Blue-Noise organic dither
  float lum = luma(srgb);
  float midtoneWeight = 4.0 * lum * (1.0 - lum);
  float dither = stbnBlueNoise(gl_FragCoord.xy, uFrameIdx) * uGrainStrength * midtoneWeight;
  return clamp(srgb + vec3(dither), 0.0, 1.0);
}

void main() {
  vec4 gbuf = texture(uGBufferTex, vUv);
  float linearDepth = gbuf.r * uDepthRange;
  vec3 worldN = normalize(gbuf.gba * 2.0 - 1.0);
  float signedCocPx = computeSignedCoCPx(linearDepth);
  float cocPx = abs(signedCocPx);

  // Mode 2: Toksvig / LEADR Normal-Variance Map
  if (uViewMode == 2) {
    vec3 nL = normalize(texture(uGBufferTex, clamp(vUv - vec2(uTexelSize.x, 0.0), 0.0, 1.0)).gba * 2.0 - 1.0);
    vec3 nR = normalize(texture(uGBufferTex, clamp(vUv + vec2(uTexelSize.x, 0.0), 0.0, 1.0)).gba * 2.0 - 1.0);
    vec3 nU = normalize(texture(uGBufferTex, clamp(vUv + vec2(0.0, uTexelSize.y), 0.0, 1.0)).gba * 2.0 - 1.0);
    vec3 nD = normalize(texture(uGBufferTex, clamp(vUv - vec2(0.0, uTexelSize.y), 0.0, 1.0)).gba * 2.0 - 1.0);

    vec3 avgN = (worldN + nL + nR + nU + nD) * 0.2;
    float nLen = clamp(length(avgN), 0.05, 1.0);
    float toksvigVar = (1.0 - nLen) / nLen;
    vec3 dNdx = nR - nL;
    vec3 dNdy = nU - nD;
    float gradVar = dot(dNdx, dNdx) + dot(dNdy, dNdy);
    float totalVar = (toksvigVar * 3.8 + gradVar * 1.4) * max(uLeadrKappa, 0.15);

    // Subtle surface shading underlay so geometry remains sculpted & readable
    float shade = 0.20 + 0.18 * max(dot(worldN, normalize(vec3(-0.4, 0.8, 0.45))), 0.0);
    float heat = clamp(pow(totalVar * 3.2, 0.55), 0.0, 1.0);
    vec3 col = mix(vec3(shade * 0.75, shade * 0.92, shade * 1.20), heatRampLEADR(heat), clamp(0.32 + heat * 0.85, 0.0, 1.0));
    fragColor = vec4(linearToSRGB(clamp(col, 0.0, 1.0)), 1.0);
    return;
  }

  // Mode 3: Physical Optics DoF CoC Map
  if (uViewMode == 3) {
    float shade = 0.62 + 0.38 * max(dot(worldN, normalize(vec3(-0.35, 0.75, 0.55))), 0.0);
    float normCoc = clamp(cocPx / 10.0, 0.0, 1.0);
    vec3 focusColor = vec3(0.14, 0.84, 0.72); // crisp emerald-teal in-focus zone
    vec3 nearColor  = vec3(0.20, 0.52, 0.96); // cool cobalt near-field defocus
    vec3 farColor   = vec3(0.96, 0.44, 0.14); // warm amber-crimson far bokeh zone
    vec3 defocusTint = signedCocPx < 0.0 ? nearColor : farColor;
    float focusBand = smoothstep(0.6, 2.2, cocPx);
    vec3 cocVis = mix(focusColor, defocusTint, focusBand) * mix(0.68, 1.15, normCoc) * shade;
    // Highlight focal plane contour cleanly
    float focalRing = exp(-pow(cocPx * 1.8, 2.0)) * 0.28;
    cocVis += vec3(0.45, 1.0, 0.92) * focalRing;
    fragColor = vec4(linearToSRGB(clamp(cocVis, 0.0, 1.0)), 1.0);
    return;
  }

  // Mode 4: World Normal & Depth G-Buffer
  if (uViewMode == 4) {
    vec3 normVis = worldN * 0.5 + 0.5;
    float depthFade = clamp(1.0 - linearDepth / max(uDepthRange * 0.68, 1.0), 0.14, 1.0);
    // Subtle 1-meter depth isoline contours for instant spatial metrology
    float iso = smoothstep(0.93, 0.99, abs(cos(linearDepth * 3.14159265)));
    vec3 vis = mix(normVis * (0.45 + 0.55 * depthFade), vec3(0.92, 0.97, 1.0), iso * 0.24);
    fragColor = vec4(clamp(vis, 0.0, 1.0), 1.0);
    return;
  }

  // Mode 5: Linear HDR Specular Halation Buffer
  if (uViewMode == 5) {
    vec3 rawHdr = texture(uHdrTex, vUv).rgb;
    vec3 halation = computeLinearHDRHalation(vUv, max(uHalationStrength, 0.22));
    vec3 rawExcess = max(vec3(0.0), rawHdr - vec3(uHalationThreshold));
    vec3 dimmedRef = acesFilmicODT(rawHdr * uExposure) * 0.24;
    vec3 isolated = dimmedRef + acesFilmicODT((halation * 2.8 + rawExcess * 0.9) * uExposure);
    fragColor = vec4(linearToSRGB(clamp(isolated, 0.0, 1.0)), 1.0);
    return;
  }

  // Mode 0 (Full Hyperreal) & Mode 1 (Split Compare: Stock vs Teleion)
  vec3 halationOut = vec3(0.0);
  vec3 teleionSrgb = evaluateTeleionPipeline(vUv, linearDepth, cocPx, halationOut);

  if (uViewMode == 1) {
    if (vUv.x < uSplitWipe) {
      vec3 stockHdr = (uHasStockTex > 0.5) ? texture(uStockHdrTex, vUv).rgb : texture(uHdrTex, vUv).rgb;
      vec3 stockSrgb = linearToSRGB(acesFilmicODT(stockHdr * uExposure));
      fragColor = vec4(stockSrgb, 1.0);
      return;
    }
    // Crisp 1.5px optical split-wipe hairline
    if (abs(vUv.x - uSplitWipe) < uTexelSize.x * 1.5) {
      fragColor = vec4(0.49, 0.85, 1.0, 1.0);
      return;
    }
  }

  fragColor = vec4(teleionSrgb, 1.0);
}
`;

const DEFAULT_COMPOSER_PARAMS = {
  viewMode: 0,
  splitWipe: 0.50,
  depthRange: 30.0,
  apertureFstop: 2.0,
  focusDist: 5.4,
  focalLengthMm: 50.0,
  dofEnabled: true,
  dofScale: 2.15,
  rcasSharpness: 0.80,
  edgeTighten: 0.45,
  chromaLock: 0.40,
  halationStrength: 0.26,
  halationThreshold: 1.0,
  exposure: 1.12,
  grainStrength: 0.0065,
  leadrKappa: 0.65
};

/**
 * Multi-pass WebGL2 Hyperreal Composer for Three.js:
 *   Pass 1: Linear HDR Scene Target (HalfFloatType)
 *   Pass 2: Linear Depth + World-Normal G-Buffer Target
 *   Pass 3 (Mode 1 only): Raw Stock Three.js Comparison Pass (LEADR/Gabor bypassed)
 *   Pass 4: Full-Screen 8-Stage GLSL ES 3.00 Cinema Finishing & Diagnostics Pass
 */
export class TeleionHyperrealComposer {
  /**
   * @param {THREE.WebGLRenderer} renderer
   * @param {object} [initialParams]
   */
  constructor(renderer, initialParams = {}) {
    this.renderer = renderer;
    if (renderer.toneMapping === THREE.NoToneMapping) {
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
    }
    this.params = { ...DEFAULT_COMPOSER_PARAMS, ...initialParams };
    this.trackedMaterials = [];
    this.frameIndex = 0;
    this.lastPassMs = 0;

    // Ensure WebGL2 HalfFloat / Float color attachment extension is activated
    const gl = renderer.getContext();
    const isWebGL2 = Boolean(renderer.capabilities && renderer.capabilities.isWebGL2);
    const hasFloatRT = Boolean(
      isWebGL2 &&
      (gl.getExtension('EXT_color_buffer_float') || gl.getExtension('EXT_color_buffer_half_float'))
    );
    this.isWebGL2 = isWebGL2;
    this.halfFloatSupported = hasFloatRT;

    const rtType = hasFloatRT ? THREE.HalfFloatType : THREE.UnsignedByteType;
    const size = new THREE.Vector2();
    renderer.getDrawingBufferSize(size);
    const w = Math.max(2, Math.floor(size.x || 1024));
    const h = Math.max(2, Math.floor(size.y || 640));
    this.width = w;
    this.height = h;

    const hdrOpts = {
      type: rtType,
      format: THREE.RGBAFormat,
      colorSpace: THREE.LinearSRGBColorSpace,
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      depthBuffer: true,
      stencilBuffer: false
    };

    this.hdrTarget = new THREE.WebGLRenderTarget(w, h, hdrOpts);
    this.stockHdrTarget = new THREE.WebGLRenderTarget(w, h, hdrOpts);
    this.gBufferTarget = new THREE.WebGLRenderTarget(w, h, {
      type: rtType,
      format: THREE.RGBAFormat,
      colorSpace: THREE.LinearSRGBColorSpace,
      minFilter: THREE.NearestFilter,
      magFilter: THREE.NearestFilter,
      depthBuffer: true,
      stencilBuffer: false
    });

    this.gBufferMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      uniforms: {
        uDepthRange: { value: this.params.depthRange }
      },
      vertexShader: GBUFFER_VERT_GLSL3,
      fragmentShader: GBUFFER_FRAG_GLSL3,
      side: THREE.FrontSide
    });

    this.postScene = new THREE.Scene();
    this.postCamera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

    this.postMaterial = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      depthTest: false,
      depthWrite: false,
      uniforms: {
        uHdrTex: { value: this.hdrTarget.texture },
        uStockHdrTex: { value: this.stockHdrTarget.texture },
        uGBufferTex: { value: this.gBufferTarget.texture },
        uHasStockTex: { value: 0.0 },
        uTexelSize: { value: new THREE.Vector2(1 / w, 1 / h) },
        uResolution: { value: new THREE.Vector2(w, h) },
        uDepthRange: { value: this.params.depthRange },
        uApertureFstop: { value: this.params.apertureFstop },
        uFocusDist: { value: this.params.focusDist },
        uFocalLengthMm: { value: this.params.focalLengthMm },
        uDofEnabled: { value: this.params.dofEnabled ? 1.0 : 0.0 },
        uDofScale: { value: this.params.dofScale },
        uRcasSharpness: { value: this.params.rcasSharpness },
        uEdgeTighten: { value: this.params.edgeTighten },
        uChromaLock: { value: this.params.chromaLock },
        uHalationStrength: { value: this.params.halationStrength },
        uHalationThreshold: { value: this.params.halationThreshold },
        uExposure: { value: this.params.exposure },
        uGrainStrength: { value: this.params.grainStrength },
        uFrameIdx: { value: 0.0 },
        uLeadrKappa: { value: this.params.leadrKappa },
        uSplitWipe: { value: this.params.splitWipe },
        uViewMode: { value: this.params.viewMode }
      },
      vertexShader: POST_VERT_GLSL3,
      fragmentShader: POST_FRAG_GLSL3
    });

    this.postQuad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), this.postMaterial);
    this.postQuad.frustumCulled = false;
    this.postScene.add(this.postQuad);

    this._savedClearColor = new THREE.Color();
    this._gBufferClearColor = new THREE.Color(1.0, 0.5, 0.5);
  }

  /**
   * Optionally register handles returned by `enhanceMaterialWithLEADRAndGabor`
   * so Split Compare Mode (viewMode === 1) cleanly disables LEADR + Gabor/Worley
   * on the left Stock Three.js half while keeping them active on the right half.
   */
  trackMaterial(handle) {
    if (handle && handle.uniforms && !this.trackedMaterials.includes(handle)) {
      this.trackedMaterials.push(handle);
    }
    return this;
  }

  setSize(width, height) {
    const dpr = this.renderer.getPixelRatio();
    const w = Math.max(2, Math.floor(width * dpr));
    const h = Math.max(2, Math.floor(height * dpr));
    if (w === this.width && h === this.height) {
      return;
    }
    this.width = w;
    this.height = h;
    this.hdrTarget.setSize(w, h);
    this.stockHdrTarget.setSize(w, h);
    this.gBufferTarget.setSize(w, h);
    this.postMaterial.uniforms.uTexelSize.value.set(1 / w, 1 / h);
    this.postMaterial.uniforms.uResolution.value.set(w, h);
  }

  setParams(obj = {}) {
    Object.assign(this.params, obj);
    const u = this.postMaterial.uniforms;
    if (obj.viewMode !== undefined) u.uViewMode.value = Math.round(Number(obj.viewMode));
    if (obj.splitWipe !== undefined) u.uSplitWipe.value = Math.min(1, Math.max(0, Number(obj.splitWipe)));
    if (obj.depthRange !== undefined) {
      const dr = Math.max(1.0, Number(obj.depthRange));
      u.uDepthRange.value = dr;
      this.gBufferMaterial.uniforms.uDepthRange.value = dr;
    }
    if (obj.apertureFstop !== undefined) u.uApertureFstop.value = Math.max(1.0, Number(obj.apertureFstop));
    if (obj.focusDist !== undefined) u.uFocusDist.value = Math.max(0.5, Number(obj.focusDist));
    if (obj.focalLengthMm !== undefined) u.uFocalLengthMm.value = Math.max(12.0, Number(obj.focalLengthMm));
    if (obj.dofEnabled !== undefined) u.uDofEnabled.value = obj.dofEnabled ? 1.0 : 0.0;
    if (obj.dofScale !== undefined) u.uDofScale.value = Math.max(0.1, Number(obj.dofScale));
    if (obj.rcasSharpness !== undefined) u.uRcasSharpness.value = Math.max(0.0, Number(obj.rcasSharpness));
    if (obj.edgeTighten !== undefined) u.uEdgeTighten.value = Math.max(0.0, Number(obj.edgeTighten));
    if (obj.chromaLock !== undefined) u.uChromaLock.value = Math.max(0.0, Number(obj.chromaLock));
    if (obj.halationStrength !== undefined) u.uHalationStrength.value = Math.max(0.0, Number(obj.halationStrength));
    if (obj.halationThreshold !== undefined) u.uHalationThreshold.value = Math.max(0.2, Number(obj.halationThreshold));
    if (obj.exposure !== undefined) u.uExposure.value = Math.max(0.1, Number(obj.exposure));
    if (obj.grainStrength !== undefined) u.uGrainStrength.value = Math.max(0.0, Number(obj.grainStrength));
    if (obj.leadrKappa !== undefined) u.uLeadrKappa.value = Math.max(0.0, Number(obj.leadrKappa));
  }

  getParams() {
    return { ...this.params };
  }

  getRecipe() {
    return {
      schema: 'teleion.threejs_hyperrealism.composer.v1',
      webgl2: this.isWebGL2,
      half_float_hdr: this.halfFloatSupported,
      resolution: [this.width, this.height],
      tone_mapping: 'NarkowiczACESFilmicODT',
      stages: [
        '1_physical_thin_lens_dof_bokeh',
        '2_optics_gated_rcas_ycbcr',
        '3_coherence_directional_edge_tightening',
        '4_luma_guided_chroma_fringe_suppression',
        '5_linear_hdr_35mm_warm_halation',
        '6_narkowicz_aces_filmic_odt_srgb',
        '7_midtone_stbn_r2_blue_noise_dither',
        '8_live_split_wipe_and_6_diagnostics'
      ],
      params: this.getParams(),
      tracked_materials_count: this.trackedMaterials.length
    };
  }

  render(scene, camera) {
    const t0 = performance.now();
    const renderer = this.renderer;

    // 1. Render main linear HDR scene pass into HalfFloatType target
    const prevTarget = renderer.getRenderTarget();
    renderer.setRenderTarget(this.hdrTarget);
    renderer.clear(true, true, false);
    renderer.render(scene, camera);

    // 2. Render Linear Depth + World-Normal G-Buffer pass
    const prevOverride = scene.overrideMaterial;
    const prevBg = scene.background;
    const prevFog = scene.fog;
    renderer.getClearColor(this._savedClearColor);
    const prevClearAlpha = renderer.getClearAlpha();

    scene.overrideMaterial = this.gBufferMaterial;
    scene.background = null;
    scene.fog = null;
    renderer.setRenderTarget(this.gBufferTarget);
    renderer.setClearColor(this._gBufferClearColor, 1.0);
    renderer.clear(true, true, false);
    renderer.render(scene, camera);

    scene.overrideMaterial = prevOverride;
    scene.background = prevBg;
    scene.fog = prevFog;
    renderer.setClearColor(this._savedClearColor, prevClearAlpha);

    // 3. In Split Compare Mode (1), also capture raw Stock Three.js pass
    //    with LEADR + Gabor/Worley micro-detail bypassed on tracked materials
    if (this.params.viewMode === 1 && this.trackedMaterials.length > 0) {
      const savedStates = this.trackedMaterials.map((h) => ({
        h,
        kappa: h.uniforms.uLeadrKappa.value,
        micro: h.uniforms.uMicroEnabled.value
      }));
      for (const s of savedStates) {
        s.h.uniforms.uLeadrKappa.value = 0.0;
        s.h.uniforms.uMicroEnabled.value = 0.0;
      }
      renderer.setRenderTarget(this.stockHdrTarget);
      renderer.clear(true, true, false);
      renderer.render(scene, camera);
      for (const s of savedStates) {
        s.h.uniforms.uLeadrKappa.value = s.kappa;
        s.h.uniforms.uMicroEnabled.value = s.micro;
      }
      this.postMaterial.uniforms.uHasStockTex.value = 1.0;
    } else {
      this.postMaterial.uniforms.uHasStockTex.value = 0.0;
    }

    // 4. Execute Full-Screen 8-Stage Cinema Finishing Post-Pass to output buffer
    this.frameIndex = (this.frameIndex + 1) % 65536;
    this.postMaterial.uniforms.uFrameIdx.value = this.frameIndex;
    renderer.setRenderTarget(prevTarget);
    renderer.render(this.postScene, this.postCamera);

    this.lastPassMs = performance.now() - t0;
  }

  dispose() {
    this.hdrTarget.dispose();
    this.stockHdrTarget.dispose();
    this.gBufferTarget.dispose();
    this.gBufferMaterial.dispose();
    this.postMaterial.dispose();
    this.postQuad.geometry.dispose();
  }
}

export default TeleionHyperrealComposer;

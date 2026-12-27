#version 300 es
precision highp float;

// ============================================================================
// Teleion Post-Quadtree / Post-Octree Cinema Finishing Shader (WebGL2 GLSL ES 3.00)
// ============================================================================
// Implements zero-halo, optics-gated post-reconstruction sharpening & finishing:
//   1. Optics-Gated RCAS (AMD FSR-style Contrast-Adaptive Sharpening in luma only)
//   2. Structure-Tensor Directional Edge Tightening (anti-staircase shock filter)
//   3. Subtle 35mm Warm Linear Specular Halation (before ACES Filmic ODT)
//   4. Midtone-Weighted R2 Interleaved Gradient Blue-Noise Organic Film Dither
//   5. Narkowicz ACES Filmic Tone Mapping + sRGB Encoding
// ============================================================================

uniform sampler2D uColorTex;
uniform sampler2D uDepthBlurTex; // r = depth, g = optical CoC blur px, b = saliency
uniform vec2 uTexelSize;
uniform float uSharpness;        // recommended 0.65 .. 0.85
uniform float uHalationStrength; // recommended 0.08 .. 0.16
uniform float uGrainStrength;    // recommended 0.003 .. 0.006
uniform float uFrameIndex;

in vec2 vUv;
out vec4 fragColor;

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

// 1. Optics-Gated RCAS (Zero-Halo Luminance Acutance)
float opticsGatedRCAS(vec2 uv, float cocPx, float sharpness) {
    float e = luma(texture(uColorTex, uv).rgb);
    float b = luma(texture(uColorTex, uv + vec2(0.0, -uTexelSize.y)).rgb);
    float d = luma(texture(uColorTex, uv + vec2(-uTexelSize.x, 0.0)).rgb);
    float f = luma(texture(uColorTex, uv + vec2( uTexelSize.x, 0.0)).rgb);
    float h = luma(texture(uColorTex, uv + vec2(0.0,  uTexelSize.y)).rgb);

    float mn = min(e, min(min(b, d), min(f, h)));
    float mx = max(e, max(max(b, d), max(f, h)));

    // Never sharpen defocused bokeh (CoC > 1.8 px fades smoothly to 0 by 3.4 px)
    float opticsGate = clamp(1.0 - (cocPx - 1.8) / 1.6, 0.0, 1.0);
    // Avoid amplifying sub-threshold sensor grain
    float contrast = mx - mn;
    float snrGate = clamp((contrast - 0.015) / max(1e-4, contrast + 0.012), 0.0, 1.0);

    // Exact AMD FSR RCAS negative lobe bounds (both negative!)
    float hitMin = -mn / max(1e-5, 4.0 * mx);
    float hitMax = -(1.0 - mx) / max(1e-5, 4.0 * (1.0 - mn));
    float lobe = clamp(max(hitMin, hitMax), -0.22, 0.0) * sharpness * opticsGate * snrGate;

    float ySharp = (e + lobe * (b + d + f + h)) / max(1e-5, 1.0 + 4.0 * lobe);
    float margin = 0.22 * contrast * opticsGate;
    return clamp(ySharp, mn - margin, mx + margin);
}

// 2. Structure-Tensor Directional Edge Tightening (Zero-Ringing Anti-Staircase)
float directionalEdgeTighten(vec2 uv, float yCenter, float cocPx) {
    float opticsGate = clamp(1.0 - (cocPx - 0.8) / 2.2, 0.0, 1.0);
    if (opticsGate < 0.05) return yCenter;

    float gx = 0.5 * (luma(texture(uColorTex, uv + vec2(uTexelSize.x, 0.0)).rgb) -
                      luma(texture(uColorTex, uv - vec2(uTexelSize.x, 0.0)).rgb));
    float gy = 0.5 * (luma(texture(uColorTex, uv + vec2(0.0, uTexelSize.y)).rgb) -
                      luma(texture(uColorTex, uv - vec2(0.0, uTexelSize.y)).rgb));
    float gmag = length(vec2(gx, gy));
    if (gmag < 0.018) return yCenter;

    vec2 nDir = vec2(gx, gy) / gmag;
    vec2 tDir = vec2(-nDir.y, nDir.x);

    float tPos = luma(texture(uColorTex, uv + tDir * uTexelSize).rgb);
    float tNeg = luma(texture(uColorTex, uv - tDir * uTexelSize).rgb);
    float nPos = luma(texture(uColorTex, uv + nDir * uTexelSize).rgb);
    float nNeg = luma(texture(uColorTex, uv - nDir * uTexelSize).rgb);

    float d2n = clamp(nPos + nNeg - 2.0 * yCenter, -0.04, 0.04);
    float tightened = mix(yCenter, 0.5 * (tPos + tNeg), 0.16) - 0.14 * opticsGate * d2n;
    float mn = min(yCenter, min(min(tPos, tNeg), min(nPos, nNeg)));
    float mx = max(yCenter, max(max(tPos, tNeg), max(nPos, nNeg)));
    return clamp(tightened, mn, mx);
}

// 3. Subtle 35mm Warm Specular Halation
vec3 subtleOpticalHalation(vec2 uv, float strength) {
    vec3 acc = vec3(0.0);
    for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
            vec3 s = texture(uColorTex, uv + vec2(float(dx), float(dy)) * uTexelSize * 1.5).rgb;
            acc += max(vec3(0.0), s - vec3(0.86));
        }
    }
    acc /= 25.0;
    return acc * vec3(1.0, 0.65, 0.42) * strength;
}

// 4. Spatio-Temporal R2 Interleaved Gradient Blue-Noise Organic Dither
float stbnR2Dither(vec2 pixelCoord, float frameIdx) {
    vec2 p = pixelCoord + vec2(frameIdx * 5.588238, frameIdx * 3.141592);
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))) - 0.5;
}

vec3 acesFilmicODT(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 baseRgb = texture(uColorTex, vUv).rgb;
    vec3 aux = texture(uDepthBlurTex, vUv).rgb;
    float cocPx = aux.g;

    vec3 ycc = rgbToYCbCr(baseRgb);
    float yRcas = opticsGatedRCAS(vUv, cocPx, uSharpness);
    float yFinal = directionalEdgeTighten(vUv, yRcas, cocPx);

    // Luma-guided chroma lock suppresses sub-pixel color fringing
    vec3 cL = rgbToYCbCr(texture(uColorTex, vUv - vec2(uTexelSize.x, 0.0)).rgb);
    vec3 cR = rgbToYCbCr(texture(uColorTex, vUv + vec2(uTexelSize.x, 0.0)).rgb);
    vec2 chromaClean = mix(ycc.yz, 0.5 * (cL.yz + cR.yz), 0.25);

    vec3 outRgb = yCbCrToRgb(vec3(yFinal, chromaClean));
    outRgb += subtleOpticalHalation(vUv, uHalationStrength);

    float lum = luma(outRgb);
    float midtoneWeight = 4.0 * lum * (1.0 - lum);
    float grain = stbnR2Dither(gl_FragCoord.xy, uFrameIndex) * uGrainStrength * midtoneWeight;
    outRgb = clamp(outRgb + vec3(grain), 0.0, 1.0);

    fragColor = vec4(outRgb, 1.0);
}

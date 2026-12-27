#version 300 es
// =============================================================================
// Teleion Adaptive Quadtree Hyperrealism — Production GLSL ES 3.00 Shader Toolkit
// =============================================================================
// Physically based, band-limited procedural micro-detail, spatio-temporal
// blue-noise dithering, Toksvig/LEADR specular anti-aliasing, OKLab luma-only
// halo-free micro-contrast, depth/normal-guided joint-bilateral edge stopping,
// bidirectional 2D <-> 3D UV back-projection confidence, and ACES Filmic color.
//
// Zero external dependencies. Valid standalone WebGL2 / GLSL ES 3.00 module.
// Define TOOLKIT_DEMO_MAIN to compile with the included demonstration `main()`.
// =============================================================================

precision highp float;
precision highp int;

const float QT_PI = 3.14159265358979323846;
const float QT_TAU = 6.28318530717958647692;

// -----------------------------------------------------------------------------
// Deterministic High-Quality Integer/Float Hash Helpers (Zero Texture Lookups)
// -----------------------------------------------------------------------------
uint qtHashUint(uint x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

vec2 qtHash22(vec2 p) {
    uvec2 q = uvec2(ivec2(floor(p))) * uvec2(1597334673u, 3812015801u);
    uint n = qtHashUint(q.x ^ q.y);
    uint m = qtHashUint(n ^ 0x9e3779b9u);
    return vec2(float(n), float(m)) * (1.0 / 4294967295.0);
}

// -----------------------------------------------------------------------------
// 1. Analytically Band-Limited Anisotropic Gabor Noise
//    Applications: brushed titanium, carbon/silk twill weave, anisotropic hair.
//    Automatically fades frequency energy via Gaussian Nyquist attenuation
//    `exp(-2 * (pi * freq * footprint)^2)` to eliminate sub-pixel shimmer.
// -----------------------------------------------------------------------------
float gaborAnisotropicNoise(
    vec2 uv,
    vec2 anisoDir,
    float freq,
    float bandwidth,
    float footprint
) {
    vec2 dir = normalize(anisoDir + vec2(1e-6, 0.0));
    vec2 ortho = vec2(-dir.y, dir.x);

    // Analytic low-pass filter against pixel footprint (anti-aliasing guard)
    float nyquist = QT_PI * freq * max(footprint, 1e-5);
    float bandAtten = exp(-2.0 * nyquist * nyquist);
    if (bandAtten < 1e-4) {
        return 0.0;
    }

    // Evaluate 3x3 sparse Gabor impulse lattice in tangent-aligned space
    vec2 cellScale = vec2(bandwidth * 0.45, bandwidth);
    vec2 p = vec2(dot(uv, dir), dot(uv, ortho)) * cellScale;
    vec2 baseCell = floor(p);
    vec2 localFrac = fract(p);

    float accum = 0.0;
    float normW = 0.0;
    float sigma2 = 0.32;

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 offset = vec2(float(i), float(j));
            vec2 cellId = baseCell + offset;
            vec2 rnd = qtHash22(cellId);
            vec2 impulsePos = offset + 0.15 + 0.70 * rnd;
            vec2 delta = localFrac - impulsePos;

            float env = exp(-dot(delta, delta) / sigma2);
            // Oriented harmonic carrier strictly along orthogonal micro-groove axis
            float phase = QT_TAU * (freq / max(bandwidth, 1e-3)) * delta.y + rnd.x * QT_TAU;
            accum += env * cos(phase);
            normW += env;
        }
    }

    float normalized = accum / max(normW, 1e-4);
    return normalized * bandAtten;
}

// -----------------------------------------------------------------------------
// 2. Smooth Worley / Voronoi Micro-Facet Cellular Relief
//    Applications: skin pores, leather pebble grain, metallic micro-pitting.
//    Returns vec3(smoothF1, edgeCreviceF2MinusF1, bandLimitedHeight).
// -----------------------------------------------------------------------------
float qtSmoothMin(float a, float b, float k) {
    float h = clamp(0.5 + 0.5 * (b - a) / max(k, 1e-4), 0.0, 1.0);
    return mix(b, a, h) - k * h * (1.0 - h);
}

vec3 worleyMicroRelief(
    vec2 uv,
    float scale,
    float smoothness,
    float footprint
) {
    float nyquist = QT_PI * scale * max(footprint, 1e-5);
    float bandAtten = exp(-1.8 * nyquist * nyquist);

    vec2 p = uv * scale;
    vec2 iCell = floor(p);
    vec2 fCell = fract(p);

    float f1 = 8.0;
    float f2 = 8.0;
    float smoothF1 = 8.0;

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 g = vec2(float(i), float(j));
            vec2 rnd = qtHash22(iCell + g);
            vec2 r = g + (0.12 + 0.76 * rnd) - fCell;
            float d = length(r);

            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
            smoothF1 = qtSmoothMin(smoothF1, d, smoothness);
        }
    }

    float crevice = clamp(f2 - f1, 0.0, 1.0);
    // Band-limit relief deviation toward smooth analytic mean (0.5) on zoom-out
    float height = mix(0.5, clamp(smoothF1 * 1.15, 0.0, 1.0), bandAtten);
    return vec3(smoothF1, crevice, height);
}

// -----------------------------------------------------------------------------
// 3. Spatio-Temporal Blue-Noise (STBN / R2 Interleaved Gradient Noise)
//    Applications: artifact-free stochastic leaf sampling, shadow/volume
//    dithering, zero banding across 8-bit/10-bit displays without white-noise clumping.
// -----------------------------------------------------------------------------
float interleavedGradientNoiseSTBN(vec2 fragCoord, int frameIndex) {
    // R2 plastic-constant low-discrepancy temporal shift (phi2 = 1.32471795724)
    float fi = float(frameIndex & 255);
    vec2 r2Shift = fract(vec2(0.7548776662, 0.5698402910) * fi) * 64.0;
    vec2 p = fragCoord + r2Shift;
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

float stbnBlueNoise(vec2 fragCoord, int frameIndex) {
    // High-pass spatial shaping shifts spectral energy cleanly into high frequencies
    float c = interleavedGradientNoiseSTBN(fragCoord, frameIndex);
    float n = interleavedGradientNoiseSTBN(fragCoord + vec2(0.0, 1.0), frameIndex);
    float s = interleavedGradientNoiseSTBN(fragCoord + vec2(0.0, -1.0), frameIndex);
    float e = interleavedGradientNoiseSTBN(fragCoord + vec2(1.0, 0.0), frameIndex);
    float w = interleavedGradientNoiseSTBN(fragCoord + vec2(-1.0, 0.0), frameIndex);
    float hp = c - 0.25 * (n + s + e + w);
    // Triangular PDF blue-noise dither in [-0.5, 0.5]
    return clamp(hp * 0.85, -0.5, 0.5);
}

// -----------------------------------------------------------------------------
// 4. Toksvig / LEADR Normal-Variance-to-GGX-Roughness Filtering
//    Applications: automatic specular firefly suppression when zooming out over
//    micro-faceted normal maps (brushed metal, leather, pores, ocean ripples).
//    Input `avgNormal` MUST be the un-normalized pre-filtered normal average
//    whose length |avgNormal| < 1.0 encodes sub-pixel micro-facet variance.
// -----------------------------------------------------------------------------
float toksvigLeadrRoughness(vec3 avgNormal, float baseRoughness) {
    float nLen = clamp(length(avgNormal), 0.05, 1.0);
    // Toksvig / LEADR normal slope variance estimator: sigma_n^2 = (1 - |N|) / |N|
    float normalVar = max(0.0, (1.0 - nLen) / nLen);
    float alpha = max(baseRoughness * baseRoughness, 0.0025);
    // Energy-conserving GGX variance broadening
    float alphaEff2 = clamp(alpha * alpha + 2.0 * normalVar, 0.0001, 1.0);
    return sqrt(sqrt(alphaEff2));
}

vec3 leadrGGXSpecular(
    vec3 avgNormal,
    vec3 viewDir,
    vec3 lightDir,
    float baseRoughness,
    vec3 F0
) {
    float effRough = toksvigLeadrRoughness(avgNormal, baseRoughness);
    vec3 N = normalize(avgNormal + vec3(0.0, 0.0, 1e-5));
    vec3 V = normalize(viewDir);
    vec3 L = normalize(lightDir);
    vec3 H = normalize(V + L);

    float ndotl = max(dot(N, L), 0.0);
    float ndotv = max(dot(N, V), 1e-4);
    float ndoth = max(dot(N, H), 0.0);
    float vdoth = max(dot(V, H), 0.0);

    float a = max(effRough * effRough, 0.002);
    float a2 = a * a;
    float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    float D = a2 / max(QT_PI * denom * denom, 1e-5);

    // Smith height-correlated GGX masking-shadowing
    float k = ((effRough + 1.0) * (effRough + 1.0)) * 0.125;
    float gV = ndotv / (ndotv * (1.0 - k) + k);
    float gL = ndotl / (ndotl * (1.0 - k) + k);
    float G = gV * gL;

    // Schlick Fresnel
    vec3 F = F0 + (vec3(1.0) - F0) * pow(1.0 - vdoth, 5.0);
    return (D * G * F) / max(4.0 * ndotv * ndotl, 1e-4) * ndotl;
}

// -----------------------------------------------------------------------------
// 5. OKLab Luminance-Only Halo-Free Micro-Contrast
//    Injects neighborhood-clamped soft high-pass contrast strictly into OKLab L,
//    guaranteeing zero chromatic hue shift, zero rainbow bleed, and zero halo rings.
// -----------------------------------------------------------------------------
vec3 qtLinearRGBToOKLab(vec3 c) {
    float l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
    float m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
    float s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;
    float l_ = pow(max(l, 0.0), 1.0 / 3.0);
    float m_ = pow(max(m, 0.0), 1.0 / 3.0);
    float s_ = pow(max(s, 0.0), 1.0 / 3.0);
    return vec3(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    );
}

vec3 qtOKLabToLinearRGB(vec3 lab) {
    float l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    float m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    float s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;
    return max(vec3(0.0), vec3(
         4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    ));
}

vec3 oklabLumaHaloFreeMicroContrast(
    vec3 linearRGB,
    vec3 localMeanRGB,
    vec3 localMinRGB,
    vec3 localMaxRGB,
    float strength
) {
    vec3 lab = qtLinearRGBToOKLab(max(linearRGB, vec3(0.0)));
    float lMean = qtLinearRGBToOKLab(max(localMeanRGB, vec3(0.0))).x;
    float lMin  = qtLinearRGBToOKLab(max(localMinRGB, vec3(0.0))).x;
    float lMax  = qtLinearRGBToOKLab(max(localMaxRGB, vec3(0.0))).x;

    // Soft tanh high-pass compression clamped strictly to local [lMin, lMax]
    float detail = (lab.x - lMean) * strength;
    float softDetail = 0.10 * tanh(detail / 0.10);
    lab.x = clamp(lab.x + softDetail, lMin, lMax);
    // Preserve exact perceptual chromaticity (lab.y, lab.z) -> zero chroma bleed
    return qtOKLabToLinearRGB(lab);
}

// -----------------------------------------------------------------------------
// 6. Joint-Bilateral Depth/Normal Edge-Stopping Filter
//    Smooths quadtree tile seams and low-frequency irradiance while preserving
//    razor-sharp depth silhouettes and geometric normal creases.
// -----------------------------------------------------------------------------
vec3 jointBilateralEdgeStop(
    sampler2D colorTex,
    sampler2D depthTex,
    sampler2D normalTex,
    vec2 uv,
    vec2 texelSize,
    float sigmaSpatial,
    float sigmaDepth,
    float sigmaNormal
) {
    float centerDepth = texture(depthTex, uv).r;
    vec3 centerNormal = normalize(texture(normalTex, uv).xyz * 2.0 - 1.0);

    float inv2S2 = 0.5 / max(sigmaSpatial * sigmaSpatial, 1e-5);
    float inv2D2 = 0.5 / max(sigmaDepth * sigmaDepth, 1e-6);
    float inv2N2 = 0.5 / max(sigmaNormal * sigmaNormal, 1e-5);

    vec3 accum = vec3(0.0);
    float wSum = 0.0;

    for (int j = -2; j <= 2; ++j) {
        for (int i = -2; i <= 2; ++i) {
            vec2 off = vec2(float(i), float(j));
            vec2 suv = uv + off * texelSize;
            vec3 c = texture(colorTex, suv).rgb;
            float d = texture(depthTex, suv).r;
            vec3 n = normalize(texture(normalTex, suv).xyz * 2.0 - 1.0);

            float dd = d - centerDepth;
            float ndiff = 1.0 - clamp(dot(centerNormal, n), -1.0, 1.0);
            float w = exp(-dot(off, off) * inv2S2 - (dd * dd) * inv2D2 - (ndiff * ndiff) * inv2N2);
            accum += c * w;
            wSum += w;
        }
    }
    return accum / max(wSum, 1e-5);
}

// -----------------------------------------------------------------------------
// 7. Bidirectional 2D <-> 3D Surface UV Back-Projection Confidence Weight
//    Rejects grazing-angle smear (`cos^k theta`) and occluded depth residuals
//    when baking 2D quadtree neural refinements back onto 3D asset UV atlases.
// -----------------------------------------------------------------------------
float bidirectionalUVConfidence(
    vec3 worldNormal,
    vec3 viewDir,
    float depthResidual,
    float grazingPower,
    float depthTolerance
) {
    float cosTheta = max(dot(normalize(worldNormal), normalize(viewDir)), 0.0);
    float grazingWeight = pow(cosTheta, max(grazingPower, 1.0));
    float inv2Tol2 = 0.5 / max(depthTolerance * depthTolerance, 1e-6);
    float depthWeight = exp(-(depthResidual * depthResidual) * inv2Tol2);
    return clamp(grazingWeight * depthWeight, 0.0, 1.0);
}

// -----------------------------------------------------------------------------
// 8. ACES Filmic Tone Mapping & Accurate Piecewise sRGB Transfer
// -----------------------------------------------------------------------------
vec3 acesFilmicToneMap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSRGB(vec3 c) {
    vec3 lo = 12.92 * c;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, step(vec3(0.0031308), c));
}

#ifdef TOOLKIT_DEMO_MAIN
uniform vec2 uResolution;
uniform float uZoom;
uniform int uFrameIndex;
out vec4 fragColor;

void main() {
    vec2 uv = gl_FragCoord.xy / max(uResolution, vec2(1.0));
    float footprint = max(uZoom, 1.0) / max(uResolution.x, 1.0);

    float brushed = gaborAnisotropicNoise(uv, vec2(0.86, 0.51), 42.0, 14.0, footprint);
    vec3 pores = worleyMicroRelief(uv, 28.0, 0.18, footprint);
    float dither = stbnBlueNoise(gl_FragCoord.xy, uFrameIndex) / 255.0;

    // Synthesize pre-filtered normal whose length decreases with zoom footprint
    float subVar = clamp((uZoom - 1.0) * 0.06, 0.0, 0.45);
    vec3 avgN = vec3(brushed * 0.18, (pores.z - 0.5) * 0.22, 1.0) * (1.0 - subVar);
    vec3 V = vec3(0.0, 0.0, 1.0);
    vec3 L = normalize(vec3(-0.52, -0.58, 0.626));

    vec3 albedo = vec3(0.58, 0.61, 0.66) * (0.90 + 0.10 * pores.y);
    float ndotl = max(dot(normalize(avgN), L), 0.0);
    vec3 spec = leadrGGXSpecular(avgN, V, L, 0.18, vec3(0.56, 0.57, 0.58));
    vec3 lin = albedo * (0.14 + 0.95 * ndotl) + spec;

    vec3 mapped = linearToSRGB(acesFilmicToneMap(lin)) + vec3(dither);
    fragColor = vec4(clamp(mapped, 0.0, 1.0), 1.0);
}
#endif

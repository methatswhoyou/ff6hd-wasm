#include "field_renderer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace render {

namespace {

constexpr uint32_t kShadowSize = 1024u;

constexpr const char* kShadowWgsl = R"(
struct ShadowUbo {
    lightVP: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> u: ShadowUbo;

@vertex
fn vs_main(@location(0) aPos: vec3<f32>) -> @builtin(position) vec4<f32> {
    var clip = u.lightVP * vec4<f32>(aPos, 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;
    return clip;
}
)";

constexpr const char* kFieldGeoWgsl = R"(
diagnostic(off, derivative_uniformity);

struct GeoUbo {
    viewProj: mat4x4<f32>,
    lightVP: mat4x4<f32>,
    eye: vec3<f32>,
    fogNear: f32,
    sunDir: vec3<f32>,
    fogFar: f32,
    sunColor: vec3<f32>,
    charBase1: u32,
    ambientColor: vec3<f32>,
    charBase2: u32,
    fogColor: vec3<f32>,
    clip1X: u32,
    clip1Y: u32,
    clip2X: u32,
    clip2Y: u32,
    lightCount: u32,
    lightPosRadius: array<vec4<f32>, 8>,
    lightColorIntensity: array<vec4<f32>, 8>,
};

@group(0) @binding(0) var<uniform> u: GeoUbo;
@group(0) @binding(1) var uSnesMemory: texture_2d<u32>;
@group(0) @binding(2) var uCgram: texture_2d<u32>;
@group(0) @binding(3) var uShadow: texture_depth_2d;
@group(0) @binding(4) var uShadowSamp: sampler_comparison;

struct VsIn {
    @location(0) aPos: vec3<f32>,
    @location(1) aUv: vec2<f32>,
    @location(2) aNormal: vec3<f32>,
    @location(3) aAo: f32,
    @location(4) aMode: f32,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) vWorld: vec3<f32>,
    @location(1) vUv: vec2<f32>,
    @location(2) vNormal: vec3<f32>,
    @location(3) vAo: f32,
    @location(4) @interpolate(flat) vMode: f32,
    @location(5) vLightPos: vec4<f32>,
};

struct FragOut {
    @location(0) color: vec4<f32>,
    @location(1) normal: vec4<f32>,
};

fn vramWord(aIn: u32) -> u32 {
    let a = aIn & 0x7FFFu;
    return textureLoad(uSnesMemory, vec2<i32>(i32(a & 255u), i32(a >> 8u)), 0).r;
}

fn wramByte(offIn: u32) -> u32 {
    let off = offIn & 0x1FFFFu;
    let w = textureLoad(uSnesMemory, vec2<i32>(i32((off >> 1u) & 255u), 128 + i32(off >> 9u)), 0).r;
    if ((off & 1u) != 0u) {
        return w >> 8u;
    }
    return w & 0xFFu;
}

fn wramWord(off: u32) -> u32 {
    return wramByte(off) | (wramByte(off + 1u) << 8u);
}

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn cgramColor(index: u32) -> vec3<f32> {
    let c = textureLoad(uCgram, vec2<i32>(i32(index & 255u), 0), 0).r;
    return vec3<f32>(f32(c & 31u), f32((c >> 5u) & 31u), f32((c >> 10u) & 31u)) / 31.0;
}

fn sampleTileColor(layer: u32, px: i32, py: i32) -> vec4<f32> {
    var clipX = u.clip1X;
    var clipY = u.clip1Y;
    var mapOff = 0x10000u;
    var formOff = 0x1C000u;
    var charBase = u.charBase1;
    if (layer == 1u) {
        clipX = u.clip2X;
        clipY = u.clip2Y;
        mapOff = 0x14000u;
        formOff = 0x1C800u;
        charBase = u.charBase2;
    }
    let tx = u32(px >> 4) & clipX;
    let ty = u32(py >> 4) & clipY;
    let formId = wramByte(mapOff + ty * 256u + tx);
    let q = (u32(py >> 3) & 1u) * 2u + (u32(px >> 3) & 1u);
    let entry = wramWord(formOff + (q * 256u + formId) * 2u);
    let tile = entry & 0x3FFu;
    let pal = (entry >> 10u) & 7u;
    let hflip = (entry & 0x4000u) != 0u;
    let vflip = (entry & 0x8000u) != 0u;

    var lx = u32(px) & 7u;
    var ly = u32(py) & 7u;
    if (hflip) { lx = 7u - lx; }
    if (vflip) { ly = 7u - ly; }

    let addr = charBase + tile * 16u + ly;
    let shift = 7u - lx;
    let w0 = vramWord(addr);
    let w1 = vramWord(addr + 8u);
    let ci = ((w0 >> shift) & 1u)
           | (((w0 >> (shift + 8u)) & 1u) << 1u)
           | (((w1 >> shift) & 1u) << 2u)
           | (((w1 >> (shift + 8u)) & 1u) << 3u);
    if (ci == 0u) {
        return vec4<f32>(cgramColor(0u), 0.0);
    }
    return vec4<f32>(cgramColor(pal * 16u + ci), 1.0);
}

fn shadowFactor(lightPos: vec4<f32>) -> f32 {
    let ndc = lightPos.xyz / max(lightPos.w, 1e-5);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - 0.0025;
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    let texel = vec2<f32>(1.0 / 1024.0, 1.0 / 1024.0);
    var sum = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            sum = sum + textureSampleCompare(uShadow, uShadowSamp, uv + vec2<f32>(f32(x), f32(y)) * texel, depth);
        }
    }
    return sum / 9.0;
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    var clip = u.viewProj * vec4<f32>(in.aPos, 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;
    var lclip = u.lightVP * vec4<f32>(in.aPos, 1.0);
    lclip.z = lclip.z * 0.5 + lclip.w * 0.5;
    out.pos = clip;
    out.vWorld = in.aPos;
    out.vUv = in.aUv;
    out.vNormal = in.aNormal;
    out.vAo = in.aAo;
    out.vMode = in.aMode;
    out.vLightPos = lclip;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> FragOut {
    let p = vec2<i32>(i32(floor(in.vUv.x)), i32(floor(in.vUv.y)));
    let mode = i32(in.vMode + 0.5);
    var tc: vec4<f32>;
    if (mode == 1) {
        tc = sampleTileColor(1u, p.x, p.y);
        if (tc.a < 0.5) {
            tc = sampleTileColor(0u, p.x, p.y);
        }
    } else {
        tc = sampleTileColor(0u, p.x, p.y);
        if (mode == 3 && tc.a < 0.5) {
            discard;
        }
        if (tc.a < 0.5) {
            let tc2 = sampleTileColor(1u, p.x, p.y);
            if (tc2.a >= 0.5) {
                tc = tc2;
            }
        }
    }
    var albedo = srgbToLinear(tc.rgb);
    if (mode == 4) {
        albedo = mix(albedo, vec3<f32>(0.06, 0.24, 0.48), 0.35);
    }

    let N = normalize(in.vNormal);
    let L = normalize(u.sunDir);
    let ndl = max(dot(N, L), 0.0);
    let sh = shadowFactor(in.vLightPos);

    let hemi = 0.5 + 0.5 * N.y;
    let ambient = mix(u.ambientColor * 0.62, u.ambientColor * 1.22, hemi) * in.vAo;
    var lit = albedo * (ambient + u.sunColor * (ndl * mix(0.34, 1.0, sh)));

    // Warm self-illumination for Narshe hearth windows / emissive tiles
    if (mode == 5) {
        let luma = dot(tc.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let warm = clamp((tc.r - tc.b * 0.9) * 2.5, 0.0, 1.0);
        let winGlow = smoothstep(0.28, 0.72, luma) * (0.35 + 0.65 * warm);
        lit = lit + albedo * vec3<f32>(1.35, 0.86, 0.36) * winGlow;
    }

    // Specular sheen on water tiles
    if (mode == 4) {
        let V = normalize(u.eye - in.vWorld);
        let H = normalize(L + V);
        let spec = pow(max(dot(N, H), 0.0), 32.0) * sh;
        lit = lit + u.sunColor * (spec * 0.55);
    }

    // Dynamic point lights (lamps, crystals, torches)
    for (var i = 0u; i < u.lightCount; i = i + 1u) {
        let pr = u.lightPosRadius[i];
        let ci = u.lightColorIntensity[i];
        let d = pr.xyz - in.vWorld;
        let d2 = dot(d, d);
        let r2 = pr.w * pr.w;
        if (d2 < r2) {
            let att = (1.0 - d2 / r2);
            let pl = max(dot(N, normalize(d)), 0.15);
            lit = lit + albedo * ci.rgb * (ci.a * att * att * pl);
        }
    }

    let dist = length(in.vWorld - u.eye);
    let fogF = clamp((dist - u.fogNear) / max(u.fogFar - u.fogNear, 1.0), 0.0, 1.0);
    lit = mix(lit, u.fogColor, fogF * 0.65);

    var out: FragOut;
    out.color = vec4<f32>(lit, 1.0);
    out.normal = vec4<f32>(N * 0.5 + 0.5, 1.0);
    return out;
}
)";

constexpr const char* kFieldSpriteWgsl = R"(
diagnostic(off, derivative_uniformity);

struct SpriteUbo {
    viewProj: mat4x4<f32>,
    lightVP: mat4x4<f32>,
    sunDir: vec3<f32>,
    objTileBase1: u32,
    sunColor: vec3<f32>,
    _pad0: f32,
    ambientColor: vec3<f32>,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: SpriteUbo;
@group(0) @binding(1) var uSnesMemory: texture_2d<u32>;
@group(0) @binding(2) var uCgram: texture_2d<u32>;
@group(0) @binding(3) var uShadow: texture_depth_2d;
@group(0) @binding(4) var uShadowSamp: sampler_comparison;

struct VsIn {
    @location(0) aPos: vec3<f32>,
    @location(1) aUv: vec2<f32>,
    @location(2) aTile: f32,
    @location(3) aPal: f32,
    @location(4) aFlags: f32,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) vUv: vec2<f32>,
    @location(1) @interpolate(flat) vTile: u32,
    @location(2) @interpolate(flat) vPal: u32,
    @location(3) @interpolate(flat) vFlags: u32,
    @location(4) vLightPos: vec4<f32>,
};

fn vramWord(aIn: u32) -> u32 {
    let a = aIn & 0x7FFFu;
    return textureLoad(uSnesMemory, vec2<i32>(i32(a & 255u), i32(a >> 8u)), 0).r;
}

fn cgramColor(index: u32) -> vec3<f32> {
    let c = textureLoad(uCgram, vec2<i32>(i32(index & 255u), 0), 0).r;
    return vec3<f32>(f32(c & 31u), f32((c >> 5u) & 31u), f32((c >> 10u) & 31u)) / 31.0;
}

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    var clip = u.viewProj * vec4<f32>(in.aPos, 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;
    var lclip = u.lightVP * vec4<f32>(in.aPos + vec3<f32>(0.0, 0.0, 2.0), 1.0);
    lclip.z = lclip.z * 0.5 + lclip.w * 0.5;
    out.pos = clip;
    out.vUv = in.aUv;
    out.vTile = u32(in.aTile + 0.5);
    out.vPal = u32(in.aPal + 0.5);
    out.vFlags = u32(in.aFlags + 0.5);
    out.vLightPos = lclip;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let large = (in.vFlags & 4u) != 0u;
    let dim = select(8.0, 16.0, large);
    let px = clamp(u32(floor(in.vUv.x * dim)), 0u, u32(dim) - 1u);
    let py = clamp(u32(floor(in.vUv.y * dim)), 0u, u32(dim) - 1u);
    let subTile = in.vTile + (py >> 3u) * 16u + (px >> 3u);
    let lx = px & 7u;
    let ly = py & 7u;

    let addr = u.objTileBase1 + subTile * 16u + ly;
    let shift = 7u - lx;
    let w0 = vramWord(addr);
    let w1 = vramWord(addr + 8u);
    let ci = ((w0 >> shift) & 1u)
           | (((w0 >> (shift + 8u)) & 1u) << 1u)
           | (((w1 >> shift) & 1u) << 2u)
           | (((w1 >> (shift + 8u)) & 1u) << 3u);
    if (ci == 0u) {
        discard;
    }

    let albedo = srgbToLinear(cgramColor(128u + in.vPal * 16u + ci));
    let ndc = in.vLightPos.xyz / max(in.vLightPos.w, 1e-5);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    var sh = 1.0;
    if (all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0))) {
        sh = textureSampleCompare(uShadow, uShadowSamp, uv, ndc.z - 0.0025);
    }
    let N = normalize(vec3<f32>(0.0, 0.35, 0.94));
    let ndl = max(dot(N, normalize(u.sunDir)), 0.25);
    var lit = albedo * (u.ambientColor * 0.9 + u.sunColor * (ndl * mix(0.45, 1.0, sh)));
    // Subtle crisp HD-2D rim highlight on upper pixels
    if (in.vUv.y < 0.2) {
        lit = lit + albedo * u.sunColor * 0.18;
    }
    return vec4<f32>(lit, 1.0);
}
)";

constexpr const char* kFieldPostWgsl = R"(
struct PostUbo {
    invSize: vec2<f32>,
    focalDepth: f32,
    dofStrength: f32,
    bloomStrength: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> u: PostUbo;
@group(0) @binding(1) var uHdr: texture_2d<f32>;
@group(0) @binding(2) var uDepth: texture_depth_2d;
@group(0) @binding(3) var uSamp: sampler;
@group(0) @binding(4) var uUiOverlay: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var out: VsOut;
    let p = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
    out.uv = vec2<f32>(p.x, 1.0 - p.y);
    out.pos = vec4<f32>(p * 2.0 - vec2<f32>(1.0, 1.0), 0.0, 1.0);
    return out;
}

fn acesTonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = textureDimensions(uHdr, 0);
    let ip = clamp(vec2<i32>(i32(in.uv.x * f32(dims.x)), i32(in.uv.y * f32(dims.y))),
                   vec2<i32>(0), vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1));
    let depth = textureLoad(uDepth, ip, 0);
    let center = textureSampleLevel(uHdr, uSamp, in.uv, 0.0).rgb;

    // Tilt-shift + depth-aware Circle of Confusion
    let tiltCoc = abs(in.uv.y - 0.52) * 1.45;
    let depthCoc = abs(depth - u.focalDepth) * 6.0;
    let blurR = clamp(max(tiltCoc, depthCoc) * u.dofStrength, 0.0, 2.2);

    var acc = center * 2.0;
    var wSum = 2.0;
    var bloom = max(center - vec3<f32>(0.85), vec3<f32>(0.0));
    let offs = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, 0.0),
        vec2<f32>( 1.0, 0.0),
        vec2<f32>( 0.0, -1.0),
        vec2<f32>( 0.0,  1.0)
    );
    for (var i = 0; i < 4; i = i + 1) {
        let s = textureSampleLevel(uHdr, uSamp, clamp(in.uv + offs[i] * u.invSize * blurR * 2.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
        acc = acc + s;
        wSum = wSum + 1.0;
        let b = textureSampleLevel(uHdr, uSamp, clamp(in.uv + offs[i] * u.invSize * 5.0, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).rgb;
        bloom = bloom + max(b - vec3<f32>(0.75), vec3<f32>(0.0));
    }

    var hdr = (acc / wSum) + (bloom * 0.2) * u.bloomStrength;
    // Soft cinematic vignette
    let dv = in.uv - vec2<f32>(0.5, 0.5);
    let vig = 1.0 - dot(dv, dv) * 0.45;
    hdr = hdr * max(vig, 0.45);

    let mapped = acesTonemap(hdr);
    let srgb = pow(max(mapped, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
    let uiPx = clamp(vec2<i32>(i32(in.uv.x * 256.0), i32(in.uv.y * 224.0)),
                     vec2<i32>(0, 0), vec2<i32>(255, 223));
    let uiCol = textureLoad(uUiOverlay, uiPx, 0);
    var finalCol = srgb;
    if (uiCol.a > 0.01) {
        finalCol = mix(finalCol, uiCol.rgb, uiCol.a);
    }
    return vec4<f32>(finalCol, 1.0);
}
)";

struct alignas(16) ShadowUboData {
    float lightVP[16];
};

struct alignas(16) GeoUboData {
    float viewProj[16];
    float lightVP[16];
    float eye[3];
    float fogNear;
    float sunDir[3];
    float fogFar;
    float sunColor[3];
    uint32_t charBase1;
    float ambientColor[3];
    uint32_t charBase2;
    float fogColor[3];
    uint32_t clip1X;
    uint32_t clip1Y;
    uint32_t clip2X;
    uint32_t clip2Y;
    uint32_t lightCount;
    float lightPosRadius[8][4];
    float lightColorIntensity[8][4];
};

struct alignas(16) SpriteUboData {
    float viewProj[16];
    float lightVP[16];
    float sunDir[3];
    uint32_t objTileBase1;
    float sunColor[3];
    float _pad0;
    float ambientColor[3];
    float _pad1;
};

struct alignas(16) PostUboData {
    float invW;
    float invH;
    float focalDepth;
    float dofStrength;
    float bloomStrength;
    float _pad[3];
};

wgpu::ShaderModule compileWgsl(const wgpu::Device& dev, const char* code, const char* label) {
    if (!code || code[0] == '\0') return {};
    wgpu::ShaderSourceWGSL src{};
    src.code = code;
    wgpu::ShaderModuleDescriptor sd{};
    sd.nextInChain = &src;
    sd.label = label;
    return dev.CreateShaderModule(&sd);
}

void mulMat4(const float a[16], const float b[16], float out[16]) {
    float r[16]{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            r[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
    std::memcpy(out, r, sizeof(r));
}

void normalize3(float v[3]) {
    const float len = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len > 1e-6f) {
        v[0] /= len;
        v[1] /= len;
        v[2] /= len;
    }
}

void cross3(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

float dot3(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

void makeLookAt(const float eye[3], const float target[3], const float upHint[3], float out[16]) {
    float f[3] = {target[0] - eye[0], target[1] - eye[1], target[2] - eye[2]};
    normalize3(f);
    float s[3]{};
    cross3(f, upHint, s);
    normalize3(s);
    float u[3]{};
    cross3(s, f, u);

    std::fill(out, out + 16, 0.0f);
    out[0] = s[0];  out[4] = s[1];  out[8]  = s[2];  out[12] = -dot3(s, eye);
    out[1] = u[0];  out[5] = u[1];  out[9]  = u[2];  out[13] = -dot3(u, eye);
    out[2] = -f[0]; out[6] = -f[1]; out[10] = -f[2]; out[14] = dot3(f, eye);
    out[15] = 1.0f;
}

void makePerspectiveGL(float fovyRad, float aspect, float zn, float zf, float out[16]) {
    const float f = 1.0f / std::tan(fovyRad * 0.5f);
    std::fill(out, out + 16, 0.0f);
    out[0] = f / aspect;
    out[5] = f;
    out[10] = (zf + zn) / (zn - zf);
    out[11] = -1.0f;
    out[14] = (2.0f * zf * zn) / (zn - zf);
}

void makeOrthoGL(float l, float r, float b, float t, float zn, float zf, float out[16]) {
    std::fill(out, out + 16, 0.0f);
    out[0] = 2.0f / (r - l);
    out[5] = 2.0f / (t - b);
    out[10] = -2.0f / (zf - zn);
    out[12] = -(r + l) / (r - l);
    out[13] = -(t + b) / (t - b);
    out[14] = -(zf + zn) / (zf - zn);
    out[15] = 1.0f;
}

}  // namespace

FieldCamera FieldRenderer::buildObliqueCamera(float focusX, float focusY, float focusZ,
                                              uint32_t outW, uint32_t outH) {
    FieldCamera cam{};
    cam.eye[0] = focusX;
    cam.eye[1] = focusY + 175.0f;
    cam.eye[2] = focusZ + 175.0f;

    const float target[3] = {focusX, focusY, focusZ};
    const float up[3] = {0.0f, 1.0f, 0.0f};
    float view[16]{};
    float proj[16]{};
    makeLookAt(cam.eye, target, up, view);
    const float aspect = static_cast<float>(std::max(1u, outW)) / static_cast<float>(std::max(1u, outH));
    makePerspectiveGL(0.72f, aspect, 20.0f, 900.0f, proj);
    mulMat4(proj, view, cam.viewProj);

    // Compute normalized WebGPU depth at the focal target for DoF.
    const float clipZ = cam.viewProj[2] * focusX + cam.viewProj[6] * focusY + cam.viewProj[10] * focusZ + cam.viewProj[14];
    const float clipW = cam.viewProj[3] * focusX + cam.viewProj[7] * focusY + cam.viewProj[11] * focusZ + cam.viewProj[15];
    cam.focalDepth = (clipW > 1e-4f) ? (0.5f * (clipZ / clipW) + 0.5f) : 0.85f;

    const float sunEye[3] = {focusX - 180.0f, focusY + 260.0f, focusZ + 200.0f};
    float lView[16]{};
    float lProj[16]{};
    makeLookAt(sunEye, target, up, lView);
    makeOrthoGL(-220.0f, 220.0f, -220.0f, 220.0f, 40.0f, 760.0f, lProj);
    mulMat4(lProj, lView, cam.lightVP);
    return cam;
}

bool FieldRenderer::init(const wgpu::Device& device,
                         const char* blobVertWgsl,
                         const char* blobFragWgsl,
                         uint32_t renderW,
                         uint32_t renderH,
                         wgpu::TextureFormat targetFormat) {
    renderW_ = std::max(1u, renderW);
    renderH_ = std::max(1u, renderH);

    // Allocate internal render targets.
    shadowDepth_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = kShadowSize,
                    .height = kShadowSize,
                    .format = gfx_wgpu::GlFormat::DEPTH32F,
                    .renderAttachment = true,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = false,
                    .label = "field_shadow_depth",
                });
    hdrColor_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = renderW_,
                    .height = renderH_,
                    .format = gfx_wgpu::GlFormat::RGBA16F,
                    .renderAttachment = true,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = false,
                    .label = "field_hdr_color",
                });
    normalBuf_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = renderW_,
                    .height = renderH_,
                    .format = gfx_wgpu::GlFormat::RGBA16F,
                    .renderAttachment = true,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = false,
                    .label = "field_normal_buf",
                });
    sceneDepth_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = renderW_,
                    .height = renderH_,
                    .format = gfx_wgpu::GlFormat::DEPTH32F,
                    .renderAttachment = true,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = false,
                    .label = "field_scene_depth",
                });

    wgpu::SamplerDescriptor cmpSd{};
    cmpSd.compare = wgpu::CompareFunction::Less;
    cmpSd.minFilter = wgpu::FilterMode::Linear;
    cmpSd.magFilter = wgpu::FilterMode::Linear;
    cmpSd.addressModeU = wgpu::AddressMode::ClampToEdge;
    cmpSd.addressModeV = wgpu::AddressMode::ClampToEdge;
    shadowCmpSampler_ = device.CreateSampler(&cmpSd);

    wgpu::SamplerDescriptor linSd{};
    linSd.minFilter = wgpu::FilterMode::Linear;
    linSd.magFilter = wgpu::FilterMode::Linear;
    linSd.addressModeU = wgpu::AddressMode::ClampToEdge;
    linSd.addressModeV = wgpu::AddressMode::ClampToEdge;
    linearSampler_ = device.CreateSampler(&linSd);

    shadowUbo_ = gfx_wgpu::Buffer::create(
        device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "field_shadow_ubo"});
    geoUbo_ = gfx_wgpu::Buffer::create(
        device, {512u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "field_geo_ubo"});
    blobVertUbo_ = gfx_wgpu::Buffer::create(
        device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "field_blob_vubo"});
    blobFragUbo_ = gfx_wgpu::Buffer::create(
        device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "field_blob_fubo"});
    spriteUbo_ = gfx_wgpu::Buffer::create(
        device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "field_sprite_ubo"});
    postUbo_ = gfx_wgpu::Buffer::create(
        device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "field_post_ubo"});

    // 1. Shadow pipeline (depth-only)
    {
        wgpu::ShaderModule mod = compileWgsl(device, kShadowWgsl, "field_shadow_wgsl");
        wgpu::BindGroupLayoutEntry e{};
        e.binding = 0;
        e.visibility = wgpu::ShaderStage::Vertex;
        e.buffer.type = wgpu::BufferBindingType::Uniform;
        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = 1;
        bgld.entries = &e;
        shadowBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &shadowBgl_;
        wgpu::PipelineLayout layout = device.CreatePipelineLayout(&pld);

        wgpu::VertexAttribute attr{};
        attr.format = wgpu::VertexFormat::Float32x3;
        attr.offset = 0;
        attr.shaderLocation = 0;
        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(ff6::FieldVertex);
        vbl.attributeCount = 1;
        vbl.attributes = &attr;

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;
        ds.depthBias = 2;
        ds.depthBiasSlopeScale = 1.5f;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = layout;
        rpd.vertex.module = mod;
        rpd.vertex.entryPoint = "vs_main";
        rpd.vertex.bufferCount = 1;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.depthStencil = &ds;
        shadowPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 2. HD-2D Geometry MRT pipeline
    {
        wgpu::ShaderModule mod = compileWgsl(device, kFieldGeoWgsl, "field_geo_wgsl");
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        e[0].binding = 0;
        e[0].visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
        e[0].buffer.type = wgpu::BufferBindingType::Uniform;
        e[1].binding = 1;
        e[1].visibility = wgpu::ShaderStage::Fragment;
        e[1].texture.sampleType = wgpu::TextureSampleType::Uint;
        e[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[2].binding = 2;
        e[2].visibility = wgpu::ShaderStage::Fragment;
        e[2].texture.sampleType = wgpu::TextureSampleType::Uint;
        e[2].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[3].binding = 3;
        e[3].visibility = wgpu::ShaderStage::Fragment;
        e[3].texture.sampleType = wgpu::TextureSampleType::Depth;
        e[3].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[4].binding = 4;
        e[4].visibility = wgpu::ShaderStage::Fragment;
        e[4].sampler.type = wgpu::SamplerBindingType::Comparison;

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        geoBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &geoBgl_;
        wgpu::PipelineLayout layout = device.CreatePipelineLayout(&pld);

        std::array<wgpu::VertexAttribute, 5> attrs{};
        attrs[0].format = wgpu::VertexFormat::Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = wgpu::VertexFormat::Float32x2; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        attrs[2].format = wgpu::VertexFormat::Float32x3; attrs[2].offset = 20; attrs[2].shaderLocation = 2;
        attrs[3].format = wgpu::VertexFormat::Float32;   attrs[3].offset = 32; attrs[3].shaderLocation = 3;
        attrs[4].format = wgpu::VertexFormat::Float32;   attrs[4].offset = 36; attrs[4].shaderLocation = 4;

        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(ff6::FieldVertex);
        vbl.attributeCount = attrs.size();
        vbl.attributes = attrs.data();

        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;

        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = "fs_main";
        fs.targetCount = targets.size();
        fs.targets = targets.data();

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = layout;
        rpd.vertex.module = mod;
        rpd.vertex.entryPoint = "vs_main";
        rpd.vertex.bufferCount = 1;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        geoPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 3. Real Phase 3 generated field_blob.{vert,frag}.wgsl contact shadow pipeline
    {
        wgpu::ShaderModule vm = compileWgsl(device, blobVertWgsl, "field_blob.vert");
        wgpu::ShaderModule fm = compileWgsl(device, blobFragWgsl, "field_blob.frag");
        if (!vm || !fm) {
            std::fprintf(stderr, "[field_renderer] Missing field_blob WGSL shaders\n");
            return false;
        }
        wgpu::BindGroupLayoutEntry e0{};
        e0.binding = 0;
        e0.visibility = wgpu::ShaderStage::Vertex;
        e0.buffer.type = wgpu::BufferBindingType::Uniform;
        wgpu::BindGroupLayoutDescriptor b0{};
        b0.entryCount = 1;
        b0.entries = &e0;
        blobBgl0_ = device.CreateBindGroupLayout(&b0);

        wgpu::BindGroupLayoutEntry e1{};
        e1.binding = 0;
        e1.visibility = wgpu::ShaderStage::Fragment;
        e1.buffer.type = wgpu::BufferBindingType::Uniform;
        wgpu::BindGroupLayoutDescriptor b1{};
        b1.entryCount = 1;
        b1.entries = &e1;
        blobBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {blobBgl0_, blobBgl1_};
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = bgls.size();
        pld.bindGroupLayouts = bgls.data();
        wgpu::PipelineLayout layout = device.CreatePipelineLayout(&pld);

        std::array<wgpu::VertexAttribute, 2> attrs{};
        attrs[0].format = wgpu::VertexFormat::Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = wgpu::VertexFormat::Float32x2; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(ff6::BlobVertex);
        vbl.attributeCount = attrs.size();
        vbl.attributes = attrs.data();

        wgpu::BlendState blend{};
        blend.color.operation = wgpu::BlendOperation::Add;
        blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
        blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
        blend.alpha.operation = wgpu::BlendOperation::Add;
        blend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        blend.alpha.dstFactor = wgpu::BlendFactor::One;

        wgpu::ColorTargetState target{};
        target.format = wgpu::TextureFormat::RGBA16Float;
        target.blend = &blend;

        wgpu::FragmentState fs{};
        fs.module = fm;
        fs.entryPoint = "main";
        fs.targetCount = 1;
        fs.targets = &target;

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::False;
        ds.depthCompare = wgpu::CompareFunction::LessEqual;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = layout;
        rpd.vertex.module = vm;
        rpd.vertex.entryPoint = "main";
        rpd.vertex.bufferCount = 1;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        blobPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 4. 3D OAM Billboard Sprite pipeline
    {
        wgpu::ShaderModule mod = compileWgsl(device, kFieldSpriteWgsl, "field_sprite_wgsl");
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        e[0].binding = 0;
        e[0].visibility = wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment;
        e[0].buffer.type = wgpu::BufferBindingType::Uniform;
        e[1].binding = 1;
        e[1].visibility = wgpu::ShaderStage::Fragment;
        e[1].texture.sampleType = wgpu::TextureSampleType::Uint;
        e[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[2].binding = 2;
        e[2].visibility = wgpu::ShaderStage::Fragment;
        e[2].texture.sampleType = wgpu::TextureSampleType::Uint;
        e[2].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[3].binding = 3;
        e[3].visibility = wgpu::ShaderStage::Fragment;
        e[3].texture.sampleType = wgpu::TextureSampleType::Depth;
        e[3].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[4].binding = 4;
        e[4].visibility = wgpu::ShaderStage::Fragment;
        e[4].sampler.type = wgpu::SamplerBindingType::Comparison;

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        spriteBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &spriteBgl_;
        wgpu::PipelineLayout layout = device.CreatePipelineLayout(&pld);

        std::array<wgpu::VertexAttribute, 5> attrs{};
        attrs[0].format = wgpu::VertexFormat::Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = wgpu::VertexFormat::Float32x2; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        attrs[2].format = wgpu::VertexFormat::Float32;   attrs[2].offset = 20; attrs[2].shaderLocation = 2;
        attrs[3].format = wgpu::VertexFormat::Float32;   attrs[3].offset = 24; attrs[3].shaderLocation = 3;
        attrs[4].format = wgpu::VertexFormat::Float32;   attrs[4].offset = 28; attrs[4].shaderLocation = 4;

        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(ff6::SpriteVertex);
        vbl.attributeCount = attrs.size();
        vbl.attributes = attrs.data();

        wgpu::ColorTargetState target{};
        target.format = wgpu::TextureFormat::RGBA16Float;

        wgpu::FragmentState fs{};
        fs.module = mod;
        fs.entryPoint = "fs_main";
        fs.targetCount = 1;
        fs.targets = &target;

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = layout;
        rpd.vertex.module = mod;
        rpd.vertex.entryPoint = "vs_main";
        rpd.vertex.bufferCount = 1;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        spritePipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 5. Post-process DoF + Bloom + ACES tonemap + UI overlay pipeline
    {
        postMod_ = compileWgsl(device, kFieldPostWgsl, "field_post_wgsl");
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        e[0].binding = 0;
        e[0].visibility = wgpu::ShaderStage::Fragment;
        e[0].buffer.type = wgpu::BufferBindingType::Uniform;
        e[1].binding = 1;
        e[1].visibility = wgpu::ShaderStage::Fragment;
        e[1].texture.sampleType = wgpu::TextureSampleType::Float;
        e[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[2].binding = 2;
        e[2].visibility = wgpu::ShaderStage::Fragment;
        e[2].texture.sampleType = wgpu::TextureSampleType::Depth;
        e[2].texture.viewDimension = wgpu::TextureViewDimension::e2D;
        e[3].binding = 3;
        e[3].visibility = wgpu::ShaderStage::Fragment;
        e[3].sampler.type = wgpu::SamplerBindingType::Filtering;
        e[4].binding = 4;
        e[4].visibility = wgpu::ShaderStage::Fragment;
        e[4].texture.sampleType = wgpu::TextureSampleType::Float;
        e[4].texture.viewDimension = wgpu::TextureViewDimension::e2D;

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        postBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &postBgl_;
        postLayout_ = device.CreatePipelineLayout(&pld);

        wgpu::RenderPipeline p = getOrCreatePostPipeline(device, targetFormat);
        (void)p;
    }

    // Pre-create static bind groups (shadow, blob0, blob1). postBg_ is built lazily with uUiOverlay.
    {
        wgpu::BindGroupEntry be{};
        be.binding = 0; be.buffer = shadowUbo_.handle(); be.size = sizeof(ShadowUboData);
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = shadowBgl_; bgd.entryCount = 1; bgd.entries = &be;
        shadowBg_ = device.CreateBindGroup(&bgd);
        ++bgCreateCount_;
    }
    {
        wgpu::BindGroupEntry e0{};
        e0.binding = 0; e0.buffer = blobVertUbo_.handle(); e0.size = 64u;
        wgpu::BindGroupDescriptor bd0{}; bd0.layout = blobBgl0_; bd0.entryCount = 1; bd0.entries = &e0;
        blobBg0_ = device.CreateBindGroup(&bd0);
        ++bgCreateCount_;
    }
    {
        wgpu::BindGroupEntry e1{};
        e1.binding = 0; e1.buffer = blobFragUbo_.handle(); e1.size = 16u;
        wgpu::BindGroupDescriptor bd1{}; bd1.layout = blobBgl1_; bd1.entryCount = 1; bd1.entries = &e1;
        blobBg1_ = device.CreateBindGroup(&bd1);
        ++bgCreateCount_;
    }

    ready_ = static_cast<bool>(shadowPipe_) && static_cast<bool>(geoPipe_) &&
             static_cast<bool>(blobPipe_) && static_cast<bool>(spritePipe_) &&
             !postPipes_.empty();
    return ready_;
}

wgpu::RenderPipeline FieldRenderer::getOrCreatePostPipeline(const wgpu::Device& device,
                                                            wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = postPipes_.find(key);
    if (it != postPipes_.end()) {
        return it->second;
    }
    wgpu::ColorTargetState target{};
    target.format = targetFormat;
    wgpu::FragmentState fs{};
    fs.module = postMod_;
    fs.entryPoint = "fs_main";
    fs.targetCount = 1;
    fs.targets = &target;

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = postLayout_;
    rpd.vertex.module = postMod_;
    rpd.vertex.entryPoint = "vs_main";
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;
    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    ++pipeCreateCount_;
    postPipes_[key] = pipe;
    return pipe;
}

void FieldRenderer::ensureMeshBuffers(const wgpu::Device& device, const ff6::FieldMesh& mesh) {
    auto ensure = [&](gfx_wgpu::Buffer& buf, uint64_t& cap, uint64_t needed,
                      wgpu::BufferUsage usage, const char* label) {
        if (needed == 0) return;
        const uint64_t aligned = ((needed + 255u) / 256u) * 256u;
        if (!buf.valid() || aligned > cap) {
            cap = std::max(aligned, cap * 2u);
            buf = gfx_wgpu::Buffer::create(device, {cap, usage | wgpu::BufferUsage::CopyDst, label});
        }
    };

    ensure(geoVbo_, geoVboCap_, static_cast<uint64_t>(mesh.vertices.size()) * sizeof(ff6::FieldVertex),
           wgpu::BufferUsage::Vertex, "field_geo_vbo");
    ensure(geoIbo_, geoIboCap_, static_cast<uint64_t>(mesh.indices.size()) * sizeof(uint32_t),
           wgpu::BufferUsage::Index, "field_geo_ibo");
    ensure(sprVbo_, sprVboCap_, static_cast<uint64_t>(mesh.spriteVerts.size()) * sizeof(ff6::SpriteVertex),
           wgpu::BufferUsage::Vertex, "field_spr_vbo");
    ensure(sprIbo_, sprIboCap_, static_cast<uint64_t>(mesh.spriteIndices.size()) * sizeof(uint32_t),
           wgpu::BufferUsage::Index, "field_spr_ibo");
    ensure(blobVbo_, blobVboCap_, static_cast<uint64_t>(mesh.blobVerts.size()) * sizeof(ff6::BlobVertex),
           wgpu::BufferUsage::Vertex, "field_blob_vbo");
    ensure(blobIbo_, blobIboCap_, static_cast<uint64_t>(mesh.blobIndices.size()) * sizeof(uint32_t),
           wgpu::BufferUsage::Index, "field_blob_ibo");
}

void FieldRenderer::render(const wgpu::Device& device,
                           const wgpu::Queue& queue,
                           const wgpu::CommandEncoder& encoder,
                           const SnesGpuState& snesGpu,
                           const ff6::FieldMesh& mesh,
                           const FieldRenderParams& params,
                           const wgpu::TextureView& targetView,
                           wgpu::TextureFormat targetFormat,
                           uint32_t outW,
                           uint32_t outH) {
    if (!ready_) return;
    ensureMeshBuffers(device, mesh);

    if (!mesh.indices.empty()) {
        geoVbo_.upload(queue, mesh.vertices.data(), mesh.vertices.size() * sizeof(ff6::FieldVertex));
        geoIbo_.upload(queue, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));
    }
    if (!mesh.spriteIndices.empty()) {
        sprVbo_.upload(queue, mesh.spriteVerts.data(), mesh.spriteVerts.size() * sizeof(ff6::SpriteVertex));
        sprIbo_.upload(queue, mesh.spriteIndices.data(), mesh.spriteIndices.size() * sizeof(uint32_t));
    }
    if (!mesh.blobIndices.empty()) {
        blobVbo_.upload(queue, mesh.blobVerts.data(), mesh.blobVerts.size() * sizeof(ff6::BlobVertex));
        blobIbo_.upload(queue, mesh.blobIndices.data(), mesh.blobIndices.size() * sizeof(uint32_t));
    }

    // Upload uniforms
    ShadowUboData su{};
    std::memcpy(su.lightVP, params.camera.lightVP, sizeof(su.lightVP));
    shadowUbo_.upload(queue, &su, sizeof(su));

    GeoUboData gu{};
    std::memcpy(gu.viewProj, params.camera.viewProj, sizeof(gu.viewProj));
    std::memcpy(gu.lightVP, params.camera.lightVP, sizeof(gu.lightVP));
    std::memcpy(gu.eye, params.camera.eye, sizeof(gu.eye));
    gu.fogNear = params.fogNear;
    std::memcpy(gu.sunDir, params.sunDir, sizeof(gu.sunDir));
    gu.fogFar = params.fogFar;
    std::memcpy(gu.sunColor, params.sunColor, sizeof(gu.sunColor));
    gu.charBase1 = params.charBase1;
    std::memcpy(gu.ambientColor, params.ambientColor, sizeof(gu.ambientColor));
    gu.charBase2 = params.charBase2;
    std::memcpy(gu.fogColor, params.fogColor, sizeof(gu.fogColor));
    gu.clip1X = params.clip1X;
    gu.clip1Y = params.clip1Y;
    gu.clip2X = params.clip2X;
    gu.clip2Y = params.clip2Y;
    gu.lightCount = std::min(params.lightCount, 8u);
    std::memcpy(gu.lightPosRadius, params.lightPosRadius, sizeof(gu.lightPosRadius));
    std::memcpy(gu.lightColorIntensity, params.lightColorIntensity, sizeof(gu.lightColorIntensity));
    geoUbo_.upload(queue, &gu, sizeof(gu));

    blobVertUbo_.upload(queue, params.camera.viewProj, 64u);
    const float blobStrengthVec[4] = {params.blobStrength, 0.0f, 0.0f, 0.0f};
    blobFragUbo_.upload(queue, blobStrengthVec, sizeof(blobStrengthVec));

    SpriteUboData spu{};
    std::memcpy(spu.viewProj, params.camera.viewProj, sizeof(spu.viewProj));
    std::memcpy(spu.lightVP, params.camera.lightVP, sizeof(spu.lightVP));
    std::memcpy(spu.sunDir, params.sunDir, sizeof(spu.sunDir));
    spu.objTileBase1 = params.objTileBase1;
    std::memcpy(spu.sunColor, params.sunColor, sizeof(spu.sunColor));
    std::memcpy(spu.ambientColor, params.ambientColor, sizeof(spu.ambientColor));
    spriteUbo_.upload(queue, &spu, sizeof(spu));

    PostUboData pu{};
    pu.invW = 1.0f / static_cast<float>(std::max(1u, renderW_));
    pu.invH = 1.0f / static_cast<float>(std::max(1u, renderH_));
    pu.focalDepth = params.camera.focalDepth;
    pu.dofStrength = params.dofStrength;
    pu.bloomStrength = params.bloomStrength;
    postUbo_.upload(queue, &pu, sizeof(pu));

    // Lazily rebuild SNES-dependent bind groups only if SnesGpuState texture handle changes.
    const WGPUTexture snesKey = snesGpu.snesMemory().handle().Get();
    if (!geoBg_ || !spriteBg_ || !postBg_ || cachedSnesKey_ != snesKey) {
        {
            std::array<wgpu::BindGroupEntry, 5> be{};
            be[0].binding = 0; be[0].buffer = geoUbo_.handle(); be[0].size = sizeof(GeoUboData);
            be[1].binding = 1; be[1].textureView = snesGpu.snesMemory().defaultView();
            be[2].binding = 2; be[2].textureView = snesGpu.cgram().defaultView();
            be[3].binding = 3; be[3].textureView = shadowDepth_.defaultView();
            be[4].binding = 4; be[4].sampler = shadowCmpSampler_;
            wgpu::BindGroupDescriptor bgd{}; bgd.layout = geoBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
            geoBg_ = device.CreateBindGroup(&bgd);
            ++bgCreateCount_;
        }
        {
            std::array<wgpu::BindGroupEntry, 5> be{};
            be[0].binding = 0; be[0].buffer = spriteUbo_.handle(); be[0].size = sizeof(SpriteUboData);
            be[1].binding = 1; be[1].textureView = snesGpu.snesMemory().defaultView();
            be[2].binding = 2; be[2].textureView = snesGpu.cgram().defaultView();
            be[3].binding = 3; be[3].textureView = shadowDepth_.defaultView();
            be[4].binding = 4; be[4].sampler = shadowCmpSampler_;
            wgpu::BindGroupDescriptor bgd{}; bgd.layout = spriteBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
            spriteBg_ = device.CreateBindGroup(&bgd);
            ++bgCreateCount_;
        }
        {
            std::array<wgpu::BindGroupEntry, 5> be{};
            be[0].binding = 0; be[0].buffer = postUbo_.handle(); be[0].size = sizeof(PostUboData);
            be[1].binding = 1; be[1].textureView = hdrColor_.defaultView();
            be[2].binding = 2; be[2].textureView = sceneDepth_.defaultView();
            be[3].binding = 3; be[3].sampler = linearSampler_;
            be[4].binding = 4; be[4].textureView = snesGpu.uiOverlay().defaultView();
            wgpu::BindGroupDescriptor bgd{}; bgd.layout = postBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
            postBg_ = device.CreateBindGroup(&bgd);
            ++bgCreateCount_;
        }
        cachedSnesKey_ = snesKey;
    }

    // Pass 1: Shadow Map
    {
        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = shadowDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = 0;
        rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        if (!mesh.indices.empty()) {
            pass.SetPipeline(shadowPipe_);
            pass.SetBindGroup(0, shadowBg_);
            pass.SetVertexBuffer(0, geoVbo_.handle(), 0, mesh.vertices.size() * sizeof(ff6::FieldVertex));
            pass.SetIndexBuffer(geoIbo_.handle(), wgpu::IndexFormat::Uint32, 0, mesh.indices.size() * sizeof(uint32_t));
            pass.DrawIndexed(static_cast<uint32_t>(mesh.indices.size()));
        }
        pass.End();
    }

    // Pass 2: MRT HD-2D Geometry
    {
        std::array<wgpu::RenderPassColorAttachment, 2> cas{};
        cas[0].view = hdrColor_.defaultView();
        cas[0].loadOp = wgpu::LoadOp::Clear;
        cas[0].storeOp = wgpu::StoreOp::Store;
        cas[0].clearValue = {params.fogColor[0], params.fogColor[1], params.fogColor[2], 1.0};
        cas[1].view = normalBuf_.defaultView();
        cas[1].loadOp = wgpu::LoadOp::Clear;
        cas[1].storeOp = wgpu::StoreOp::Store;
        cas[1].clearValue = {0.5, 1.0, 0.5, 1.0};

        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = cas.size();
        rpd.colorAttachments = cas.data();
        rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        if (!mesh.indices.empty()) {
            pass.SetPipeline(geoPipe_);
            pass.SetBindGroup(0, geoBg_);
            pass.SetVertexBuffer(0, geoVbo_.handle(), 0, mesh.vertices.size() * sizeof(ff6::FieldVertex));
            pass.SetIndexBuffer(geoIbo_.handle(), wgpu::IndexFormat::Uint32, 0, mesh.indices.size() * sizeof(uint32_t));
            pass.DrawIndexed(static_cast<uint32_t>(mesh.indices.size()));
        }
        pass.End();
    }

    // Pass 3: Real Phase 3 field_blob.{vert,frag}.wgsl contact shadows
    if (!mesh.blobIndices.empty() && params.blobStrength > 0.0f) {
        wgpu::RenderPassColorAttachment ca{};
        ca.view = hdrColor_.defaultView();
        ca.loadOp = wgpu::LoadOp::Load;
        ca.storeOp = wgpu::StoreOp::Store;

        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Load;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = 1;
        rpd.colorAttachments = &ca;
        rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(blobPipe_);
        pass.SetBindGroup(0, blobBg0_);
        pass.SetBindGroup(1, blobBg1_);
        pass.SetVertexBuffer(0, blobVbo_.handle(), 0, mesh.blobVerts.size() * sizeof(ff6::BlobVertex));
        pass.SetIndexBuffer(blobIbo_.handle(), wgpu::IndexFormat::Uint32, 0, mesh.blobIndices.size() * sizeof(uint32_t));
        pass.DrawIndexed(static_cast<uint32_t>(mesh.blobIndices.size()));
        pass.End();
    }

    // Pass 4: 3D OAM Billboard Sprites
    if (!mesh.spriteIndices.empty()) {
        wgpu::RenderPassColorAttachment ca{};
        ca.view = hdrColor_.defaultView();
        ca.loadOp = wgpu::LoadOp::Load;
        ca.storeOp = wgpu::StoreOp::Store;

        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Load;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = 1;
        rpd.colorAttachments = &ca;
        rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(spritePipe_);
        pass.SetBindGroup(0, spriteBg_);
        pass.SetVertexBuffer(0, sprVbo_.handle(), 0, mesh.spriteVerts.size() * sizeof(ff6::SpriteVertex));
        pass.SetIndexBuffer(sprIbo_.handle(), wgpu::IndexFormat::Uint32, 0, mesh.spriteIndices.size() * sizeof(uint32_t));
        pass.DrawIndexed(static_cast<uint32_t>(mesh.spriteIndices.size()));
        pass.End();
    }

    // Pass 5: Tilt-shift DoF + Bloom + ACES tonemap -> targetView
    {
        (void)outW;
        (void)outH;
        wgpu::RenderPipeline pipe = getOrCreatePostPipeline(device, targetFormat);

        wgpu::RenderPassColorAttachment ca{};
        ca.view = targetView;
        ca.loadOp = wgpu::LoadOp::Clear;
        ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = 1;
        rpd.colorAttachments = &ca;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(pipe);
        pass.SetBindGroup(0, postBg_);
        pass.Draw(3u);
        pass.End();
    }
}

}  // namespace render

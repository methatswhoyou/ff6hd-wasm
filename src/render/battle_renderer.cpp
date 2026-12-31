#include "battle_renderer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace render {

namespace {

constexpr uint32_t kShaftUboStride = 256u;

// Depth-only shadow caster shader for stage geometry and actor cards.
constexpr const char* kBattleShadowWgsl = R"(
struct ShadowUbo {
    lightVP: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> ubo: ShadowUbo;

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    var clip = ubo.lightVP * vec4<f32>(pos, 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;
    return clip;
}
)";

// 3D oblique battle floor + backdrop wall MRT shader (<= 4 sampled textures).
constexpr const char* kBattleStageWgsl = R"(
struct StageUbo {
    viewProj: mat4x4<f32>,
    lightVP: mat4x4<f32>,
    sunDir: vec3<f32>,
    bg2TilemapAdr: u32,
    sunColor: vec3<f32>,
    bg2CharBase: u32,
    ambSky: vec3<f32>,
    fieldTop: f32,
    ambGround: vec3<f32>,
    fieldBottom: f32,
    fogColor: vec3<f32>,
    horizonRow: f32,
    eye: vec3<f32>,
    lightCount: u32,
    lightPosRadius: array<vec4<f32>, 8>,
    lightColorIntensity: array<vec4<f32>, 8>,
};

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>, // SNES pixel coords (0..256, 0..152)
    @location(3) kind: f32,     // 0=floor, 1=backdrop wall
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) lightPos: vec4<f32>,
    @location(4) kind: f32,
};

struct FragOut {
    @location(0) color: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) depthCol: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ubo: StageUbo;
@group(0) @binding(1) var uSnesMemory: texture_2d<u32>;
@group(0) @binding(2) var uCgram: texture_2d<u32>;
@group(0) @binding(3) var uShadow: texture_depth_2d;
@group(0) @binding(4) var uShadowSamp: sampler_comparison;

fn vramWord(a_in: u32) -> u32 {
    let a = a_in & 0x7FFFu;
    return textureLoad(uSnesMemory, vec2<i32>(i32(a & 255u), i32(a >> 8u)), 0).r;
}

fn tilePixel4bpp(baseWord: u32, tile: u32, px: u32, py: u32) -> u32 {
    let addr = baseWord + tile * 16u + py;
    let shift = 7u - px;
    let w0 = vramWord(addr);
    let w1 = vramWord(addr + 8u);
    var res = 0u;
    res |= ((w0 >> shift) & 1u) << 0u;
    res |= ((w0 >> (shift + 8u)) & 1u) << 1u;
    res |= ((w1 >> shift) & 1u) << 2u;
    res |= ((w1 >> (shift + 8u)) & 1u) << 3u;
    return res;
}

fn bgr555(c: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(c & 31u),
        f32((c >> 5u) & 31u),
        f32((c >> 10u) & 31u)
    ) / 31.0;
}

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn sampleBg2Color(snesPx: vec2<f32>) -> vec3<f32> {
    let px = clamp(i32(floor(snesPx.x)), 0, 255);
    let py = clamp(i32(floor(snesPx.y)), i32(ubo.fieldTop), i32(ubo.fieldBottom));
    let tx = u32(px) >> 3u;
    let ty = u32(py) >> 3u;
    let entry = vramWord(ubo.bg2TilemapAdr + ty * 32u + tx);
    let tile = entry & 0x3FFu;
    let pal = (entry >> 10u) & 7u;
    var lx = u32(px) & 7u;
    var ly = u32(py) & 7u;
    if ((entry & 0x4000u) != 0u) { lx = 7u - lx; }
    if ((entry & 0x8000u) != 0u) { ly = 7u - ly; }
    let c = tilePixel4bpp(ubo.bg2CharBase, tile, lx, ly);
    let palIdx = pal * 16u + c;
    return bgr555(textureLoad(uCgram, vec2<i32>(i32(palIdx & 255u), 0), 0).r);
}

fn sampleShadowPcf(lp: vec4<f32>) -> f32 {
    if (lp.w <= 1e-4) { return 1.0; }
    let ndc = lp.xyz / lp.w;
    let uv = ndc.xy * 0.5 + vec2<f32>(0.5);
    let z = ndc.z * 0.5 + 0.5 - 0.0025;
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || z >= 1.0) {
        return 1.0;
    }
    let texel = 1.0 / 1024.0;
    var sum = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            sum += textureSampleCompareLevel(uShadow, uShadowSamp, uv + vec2<f32>(f32(dx), f32(dy)) * texel, z);
        }
    }
    return sum / 9.0;
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var clip = ubo.viewProj * vec4<f32>(v.pos, 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;
    var o: VsOut;
    o.clip = clip;
    o.world = v.pos;
    o.normal = v.normal;
    o.uv = v.uv;
    o.lightPos = ubo.lightVP * vec4<f32>(v.pos, 1.0);
    o.kind = v.kind;
    return o;
}

@fragment
fn fs_main(in: VsOut) -> FragOut {
    let srgb = sampleBg2Color(in.uv);
    let albedo = srgbToLinear(srgb);
    let lum0 = dot(srgb, vec3<f32>(0.299, 0.587, 0.114));
    let lumX = dot(sampleBg2Color(in.uv + vec2<f32>(1.0, 0.0)), vec3<f32>(0.299, 0.587, 0.114));
    let lumY = dot(sampleBg2Color(in.uv + vec2<f32>(0.0, 1.0)), vec3<f32>(0.299, 0.587, 0.114));
    var n = normalize(in.normal);
    if (in.kind < 0.5) {
        n = normalize(n - vec3<f32>((lumX - lum0) * 1.4, 0.0, (lumY - lum0) * 1.4));
    }

    var lit: vec3<f32>;
    if (in.kind > 0.5) {
        // Backdrop sky/mountains: lightly illuminated by ambient + horizon glow so sky stays vivid
        lit = albedo * (0.95 + max(dot(n, ubo.sunDir), 0.0) * 0.25);
        for (var i = 0u; i < ubo.lightCount; i = i + 1u) {
            let lp = ubo.lightPosRadius[i];
            let lc = ubo.lightColorIntensity[i];
            let d = lp.xyz - in.world;
            let dist2 = dot(d, d);
            let r2 = max(lp.w * lp.w, 1.0);
            let att = max(1.0 - dist2 / r2, 0.0);
            lit += albedo * lc.rgb * lc.w * att * att * 0.35;
        }
    } else {
        let sh = sampleShadowPcf(in.lightPos);
        let ndl = max(dot(n, ubo.sunDir), 0.0);
        let amb = mix(ubo.ambGround, ubo.ambSky, n.y * 0.5 + 0.5);
        lit = albedo * (amb + ubo.sunColor * ndl * mix(0.42, 1.0, sh));
        for (var i = 0u; i < ubo.lightCount; i = i + 1u) {
            let lp = ubo.lightPosRadius[i];
            let lc = ubo.lightColorIntensity[i];
            let d = lp.xyz - in.world;
            let dist2 = dot(d, d);
            let r2 = max(lp.w * lp.w, 1.0);
            let att = max(1.0 - dist2 / r2, 0.0);
            let pNdl = max((dot(n, normalize(d + vec3<f32>(0.0, 1e-4, 0.0))) + 0.35) / 1.35, 0.0);
            lit += albedo * lc.rgb * lc.w * att * att * pNdl;
        }
        // Subtle distance haze back toward horizon
        let dist = length(in.world - ubo.eye);
        let fog = clamp((dist - 220.0) / 360.0, 0.0, 0.45);
        lit = mix(lit, ubo.fogColor, fog);
    }

    var out: FragOut;
    out.color = vec4<f32>(lit, 1.0);
    out.normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    out.depthCol = vec4<f32>(in.clip.z, 0.0, 0.0, 1.0);
    return out;
}
)";

// 3D upright OAM actor cards (party & enemies) with live 4bpp decode + dynamic point lights.
constexpr const char* kBattleActorWgsl = R"(
struct ActorUbo {
    viewProj: mat4x4<f32>,
    lightVP: mat4x4<f32>,
    sunDir: vec3<f32>,
    objTileBase1: u32,
    sunColor: vec3<f32>,
    lightCount: u32,
    ambSky: vec3<f32>,
    _p0: f32,
    lightPosRadius: array<vec4<f32>, 8>,
    lightColorIntensity: array<vec4<f32>, 8>,
};

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tile: f32,
    @location(3) palette: f32,
    @location(4) flags: f32, // bit 0=hflip, 1=vflip, 2=large
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) lightPos: vec4<f32>,
    @location(3) tile: f32,
    @location(4) palette: f32,
    @location(5) flags: f32,
};

struct FragOut {
    @location(0) color: vec4<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) depthCol: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ubo: ActorUbo;
@group(0) @binding(1) var uSnesMemory: texture_2d<u32>;
@group(0) @binding(2) var uCgram: texture_2d<u32>;
@group(0) @binding(3) var uShadow: texture_depth_2d;
@group(0) @binding(4) var uShadowSamp: sampler_comparison;

fn vramWord(a_in: u32) -> u32 {
    let a = a_in & 0x7FFFu;
    return textureLoad(uSnesMemory, vec2<i32>(i32(a & 255u), i32(a >> 8u)), 0).r;
}

fn tilePixel4bpp(baseWord: u32, tile: u32, px: u32, py: u32) -> u32 {
    let addr = baseWord + tile * 16u + py;
    let shift = 7u - px;
    let w0 = vramWord(addr);
    let w1 = vramWord(addr + 8u);
    var res = 0u;
    res |= ((w0 >> shift) & 1u) << 0u;
    res |= ((w0 >> (shift + 8u)) & 1u) << 1u;
    res |= ((w1 >> shift) & 1u) << 2u;
    res |= ((w1 >> (shift + 8u)) & 1u) << 3u;
    return res;
}

fn bgr555(c: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(c & 31u),
        f32((c >> 5u) & 31u),
        f32((c >> 10u) & 31u)
    ) / 31.0;
}

fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@vertex
fn vs_main(v: VsIn) -> VsOut {
    var clip = ubo.viewProj * vec4<f32>(v.pos, 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;
    var o: VsOut;
    o.clip = clip;
    o.world = v.pos;
    o.uv = v.uv;
    o.lightPos = ubo.lightVP * vec4<f32>(v.pos, 1.0);
    o.tile = v.tile;
    o.palette = v.palette;
    o.flags = v.flags;
    return o;
}

@fragment
fn fs_main(in: VsOut) -> FragOut {
    let f = u32(in.flags + 0.5);
    let isLarge = (f & 4u) != 0u;
    let dim = select(8.0, 16.0, isLarge);
    let px = clamp(u32(in.uv.x * dim), 0u, select(7u, 15u, isLarge));
    let py = clamp(u32(in.uv.y * dim), 0u, select(7u, 15u, isLarge));
    let subX = px >> 3u;
    let subY = py >> 3u;
    let tile = u32(in.tile + 0.5) + subY * 16u + subX;
    let c = tilePixel4bpp(ubo.objTileBase1, tile, px & 7u, py & 7u);
    if (c == 0u) {
        discard;
    }
    let palIdx = 128u + (u32(in.palette + 0.5) & 7u) * 16u + c;
    let albedo = srgbToLinear(bgr555(textureLoad(uCgram, vec2<i32>(i32(palIdx & 255u), 0), 0).r));
    let n = vec3<f32>(0.0, 0.25, 0.97);
    var lit = albedo * (ubo.ambSky + ubo.sunColor * 0.90);
    for (var i = 0u; i < ubo.lightCount; i = i + 1u) {
        let lp = ubo.lightPosRadius[i];
        let lc = ubo.lightColorIntensity[i];
        let d = lp.xyz - in.world;
        let dist2 = dot(d, d);
        let r2 = max(lp.w * lp.w, 1.0);
        let att = max(1.0 - dist2 / r2, 0.0);
        lit += albedo * lc.rgb * lc.w * att * att * 0.95;
    }
    let rim = pow(clamp(1.0 - in.uv.y, 0.0, 1.0), 2.5) * 0.14;
    lit += ubo.sunColor * rim;

    var out: FragOut;
    out.color = vec4<f32>(lit, 1.0);
    out.normal = vec4<f32>(n * 0.5 + vec3<f32>(0.5), 1.0);
    out.depthCol = vec4<f32>(in.clip.z, 0.0, 0.0, 1.0);
    return out;
}
)";

// Fullscreen DoF + Bloom + ACES tonemap + crisp SNES BG3 ATB command panel composite.
constexpr const char* kBattlePostUiWgsl = R"(
struct PostUbo {
    invW: f32,
    invH: f32,
    focalDepth: f32,
    dofStrength: f32,
    bloomStrength: f32,
    bg3TilemapAdr: u32,
    bg3CharBase: u32,
    enableUi: u32,
    fieldBottom: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> ubo: PostUbo;
@group(0) @binding(1) var uHdr: texture_2d<f32>;
@group(0) @binding(2) var uDepth: texture_depth_2d;
@group(0) @binding(3) var uSamp: sampler;
@group(0) @binding(4) var uSnesMemory: texture_2d<u32>;
@group(0) @binding(5) var uCgram: texture_2d<u32>;
@group(0) @binding(6) var uUiOverlay: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var o: VsOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}

fn vramWord(a_in: u32) -> u32 {
    let a = a_in & 0x7FFFu;
    return textureLoad(uSnesMemory, vec2<i32>(i32(a & 255u), i32(a >> 8u)), 0).r;
}

fn tilePixel2bpp(baseWord: u32, tile: u32, px: u32, py: u32) -> u32 {
    let addr = baseWord + tile * 8u + py;
    let shift = 7u - px;
    let w = vramWord(addr);
    return ((w >> shift) & 1u) | (((w >> (shift + 8u)) & 1u) << 1u);
}

fn bgr555(c: u32) -> vec3<f32> {
    return vec3<f32>(
        f32(c & 31u),
        f32((c >> 5u) & 31u),
        f32((c >> 10u) & 31u)
    ) / 31.0;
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
    let texel = vec2<f32>(ubo.invW, ubo.invH);
    let uv = clamp(in.uv, texel * 0.5, vec2<f32>(1.0) - texel * 0.5);
    let base = textureSampleLevel(uHdr, uSamp, uv, 0.0).rgb;

    let band = smoothstep(0.28, 0.55, abs(uv.y - 0.42));
    let px = clamp(vec2<i32>(i32(uv.x / ubo.invW), i32(uv.y / ubo.invH)),
                   vec2<i32>(0), vec2<i32>(i32(1.0 / ubo.invW) - 1, i32(1.0 / ubo.invH) - 1));
    let depth = textureLoad(uDepth, px, 0);
    let dBlur = clamp(abs(depth - ubo.focalDepth) * 5.0, 0.0, 1.0);
    let coc = clamp(max(band * 0.55, dBlur * 0.25) * ubo.dofStrength, 0.0, 1.0);

    var acc = base;
    if (coc > 0.02) {
        let r = coc * 1.8 * texel;
        acc = (base * 2.0
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>( r.x, 0.0), 0.0).rgb
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(-r.x, 0.0), 0.0).rgb
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(0.0,  r.y), 0.0).rgb
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(0.0, -r.y), 0.0).rgb) / 6.0;
    }

    let br = 3.0 * texel;
    let b0 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>( br.x,  br.y), 0.0).rgb - vec3<f32>(0.70), vec3<f32>(0.0));
    let b1 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(-br.x,  br.y), 0.0).rgb - vec3<f32>(0.70), vec3<f32>(0.0));
    let b2 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>( br.x, -br.y), 0.0).rgb - vec3<f32>(0.70), vec3<f32>(0.0));
    let b3 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(-br.x, -br.y), 0.0).rgb - vec3<f32>(0.70), vec3<f32>(0.0));
    let bloom = (b0 + b1 + b2 + b3) * 0.25 * ubo.bloomStrength;

    var col = acesTonemap((acc + bloom) * 1.15);
    col = pow(col, vec3<f32>(1.0 / 2.2));
    let vd = length((uv - vec2<f32>(0.5)) * vec2<f32>(1.15, 0.95));
    col *= clamp(1.0 - vd * vd * 0.22, 0.74, 1.0);

    // Crisp pixel-accurate SNES BG3 ATB command panel overlay for bottom UI band
    if (ubo.enableUi != 0u) {
        let sx = u32(clamp(uv.x * 256.0, 0.0, 255.0));
        let sy = u32(clamp(uv.y * 224.0, 0.0, 223.0));
        if (f32(sy) >= ubo.fieldBottom) {
            let entry = vramWord(ubo.bg3TilemapAdr + (sy >> 3u) * 32u + (sx >> 3u));
            let tile = entry & 0x3FFu;
            let pal = (entry >> 10u) & 7u;
            let lx = select(sx & 7u, 7u - (sx & 7u), (entry & 0x4000u) != 0u);
            let ly = select(sy & 7u, 7u - (sy & 7u), (entry & 0x8000u) != 0u);
            let c = tilePixel2bpp(ubo.bg3CharBase, tile, lx, ly);
            if (c != 0u) {
                col = bgr555(textureLoad(uCgram, vec2<i32>(i32((pal * 4u + c) & 255u), 0), 0).r);
            } else {
                col = col * 0.25;
            }
        }
        let uiPx = clamp(vec2<i32>(i32(uv.x * 256.0), i32(uv.y * 224.0)),
                         vec2<i32>(0, 0), vec2<i32>(255, 223));
        let uiCol = textureLoad(uUiOverlay, uiPx, 0);
        if (uiCol.a > 0.01) {
            col = mix(col, uiCol.rgb, uiCol.a);
        }
    }
    return vec4<f32>(col, 1.0);
}
)";

// Byte-exact uniform writers.
template <size_t N>
inline void putF32(std::array<uint8_t, N>& buf, size_t off, float v) {
    std::memcpy(buf.data() + off, &v, 4);
}
template <size_t N>
inline void putI32(std::array<uint8_t, N>& buf, size_t off, int32_t v) {
    std::memcpy(buf.data() + off, &v, 4);
}
template <size_t N>
inline void putU32(std::array<uint8_t, N>& buf, size_t off, uint32_t v) {
    std::memcpy(buf.data() + off, &v, 4);
}
template <size_t N>
inline void putVec2(std::array<uint8_t, N>& buf, size_t off, float x, float y) {
    putF32(buf, off + 0, x);
    putF32(buf, off + 4, y);
}
template <size_t N>
inline void putVec3(std::array<uint8_t, N>& buf, size_t off, float x, float y, float z) {
    putF32(buf, off + 0, x);
    putF32(buf, off + 4, y);
    putF32(buf, off + 8, z);
}
template <size_t N>
inline void putVec4(std::array<uint8_t, N>& buf, size_t off, float x, float y, float z, float w) {
    putF32(buf, off + 0, x);
    putF32(buf, off + 4, y);
    putF32(buf, off + 8, z);
    putF32(buf, off + 12, w);
}
template <size_t N>
inline void putMat4(std::array<uint8_t, N>& buf, size_t off, const float m[16]) {
    std::memcpy(buf.data() + off, m, 64);
}

wgpu::ShaderModule compileWgsl(const wgpu::Device& device, const char* code, const char* label) {
    if (!code || code[0] == '\0') return nullptr;
    wgpu::ShaderSourceWGSL src{};
    src.code = code;
    wgpu::ShaderModuleDescriptor sd{};
    sd.nextInChain = &src;
    sd.label = label;
    return device.CreateShaderModule(&sd);
}

void mulMat4(const float a[16], const float b[16], float out[16]) {
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            out[col * 4 + row] =
                a[0 * 4 + row] * b[col * 4 + 0] +
                a[1 * 4 + row] * b[col * 4 + 1] +
                a[2 * 4 + row] * b[col * 4 + 2] +
                a[3 * 4 + row] * b[col * 4 + 3];
        }
    }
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

inline void setTexEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                        wgpu::ShaderStage vis, wgpu::TextureSampleType sampleType) {
    e.binding = binding;
    e.visibility = vis;
    e.texture.sampleType = sampleType;
    e.texture.viewDimension = wgpu::TextureViewDimension::e2D;
}

inline void setSampEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                         wgpu::ShaderStage vis, wgpu::SamplerBindingType type) {
    e.binding = binding;
    e.visibility = vis;
    e.sampler.type = type;
}

inline void setBufEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                        wgpu::ShaderStage vis, wgpu::BufferBindingType type) {
    e.binding = binding;
    e.visibility = vis;
    e.buffer.type = type;
}

struct StageVertex {
    float x, y, z;
    float nx, ny, nz;
    float u, v;
    float kind;
};
static_assert(sizeof(StageVertex) == 36);

struct ActorVertex {
    float x, y, z;
    float u, v;
    float tile;
    float palette;
    float flags;
};
static_assert(sizeof(ActorVertex) == 32);

struct BlobVertex {
    float x, y, z;
    float lx, ly, strength;
};
static_assert(sizeof(BlobVertex) == 24);

void setSpellCommonUniforms(std::array<uint8_t, 208>& u, const ff6::BattleSpellState& sp) {
    putI32(u, 0, sp.kind);
    putI32(u, 4, sp.style);
    putI32(u, 8, 0); // uRear
    putF32(u, 12, sp.size);
    putVec2(u, 16, 2.0f / 256.0f, -2.0f / 224.0f); // uScale
    putVec2(u, 24, -1.0f, 1.0f);                   // uOffset
    putVec2(u, 32, sp.centerPx[0], sp.centerPx[1]);
    putVec2(u, 40, sp.footPx[0], sp.footPx[1]);
    putVec2(u, 48, sp.floorPx[0], sp.floorPx[1]);
    putVec2(u, 56, sp.sourcePx[0], sp.sourcePx[1]);
    putVec3(u, 64, sp.color[0], sp.color[1], sp.color[2]);
    putF32(u, 76, sp.time);
    putF32(u, 80, sp.frame);
    putF32(u, 84, sp.power);
    putF32(u, 88, sp.seed);
    putF32(u, 92, 74.0f);  // uHorizon
    putF32(u, 96, 152.0f); // uBottom
}

}  // namespace

BattleCamera BattleRenderer::buildBattleCamera(uint32_t outW, uint32_t outH) {
    BattleCamera cam{};
    cam.eye[0] = 0.0f;
    cam.eye[1] = 84.0f;
    cam.eye[2] = 260.0f;
    cam.nearZ = 12.0f;
    cam.farZ = 1200.0f;

    const float target[3] = {0.0f, 6.0f, 0.0f};
    const float up[3] = {0.0f, 1.0f, 0.0f};
    makeLookAt(cam.eye, target, up, cam.view);

    float fwd[3] = {target[0] - cam.eye[0], target[1] - cam.eye[1], target[2] - cam.eye[2]};
    normalize3(fwd);
    cross3(fwd, up, cam.camRight);
    normalize3(cam.camRight);
    cross3(cam.camRight, fwd, cam.camUp);
    normalize3(cam.camUp);

    const float aspect = static_cast<float>(std::max(1u, outW)) / static_cast<float>(std::max(1u, outH));
    makePerspectiveGL(0.72f, aspect, cam.nearZ, cam.farZ, cam.proj);
    mulMat4(cam.proj, cam.view, cam.viewProj);

    const float cz = cam.viewProj[2] * target[0] + cam.viewProj[6] * target[1] + cam.viewProj[10] * target[2] + cam.viewProj[14];
    const float cw = cam.viewProj[3] * target[0] + cam.viewProj[7] * target[1] + cam.viewProj[11] * target[2] + cam.viewProj[15];
    cam.focalDepth = (cw > 1e-4f) ? (0.5f * (cz / cw) + 0.5f) : 0.85f;

    const float sunEye[3] = {-135.0f, 220.0f, 150.0f};
    float lView[16]{};
    float lProj[16]{};
    makeLookAt(sunEye, target, up, lView);
    makeOrthoGL(-190.0f, 190.0f, -150.0f, 150.0f, 30.0f, 650.0f, lProj);
    mulMat4(lProj, lView, cam.lightVPShadow);

    std::memcpy(cam.lightVPFrag, cam.lightVPShadow, sizeof(cam.lightVPFrag));
    cam.lightVPFrag[1]  = -cam.lightVPFrag[1];
    cam.lightVPFrag[5]  = -cam.lightVPFrag[5];
    cam.lightVPFrag[9]  = -cam.lightVPFrag[9];
    cam.lightVPFrag[13] = -cam.lightVPFrag[13];
    return cam;
}

bool BattleRenderer::init(const wgpu::Device& device,
                          const BattleShaderSources& shaders,
                          uint32_t renderW,
                          uint32_t renderH,
                          wgpu::TextureFormat targetFormat) {
    ready_ = false;
    renderW_ = std::max(1u, renderW);
    renderH_ = std::max(1u, renderH);
    wgpu::Queue q = device.GetQueue();

    // 1. Render targets
    shadowDepth_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = kShadowSize, .height = kShadowSize,
                                      .format = gfx_wgpu::GlFormat::DEPTH32F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "battle_shadow_depth"});
    hdrColor_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true, .copySrc = true, .copyDst = false,
                                      .label = "battle_hdr_color"});
    sceneCopy_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = false, .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "battle_scene_copy"});
    normalBuf_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "battle_normal_buf"});
    depthColor_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "battle_depth_color"});
    focusBuf_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "battle_focus_buf"});
    sceneDepth_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::DEPTH32F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "battle_scene_depth"});
    dummyRgba8_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 1u, .height = 1u, .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true, .label = "battle_dummy_rgba8"});
    {
        const uint8_t zero[4] = {0, 0, 0, 255};
        dummyRgba8_.upload2D(q, zero, 4u, 0, 0);
    }

    // 2. Samplers
    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.compare = wgpu::CompareFunction::LessEqual;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        shadowCmpSampler_ = device.CreateSampler(&sd);
    }
    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        linearClampSampler_ = device.CreateSampler(&sd);
    }

    // 3. Static 3D oblique battle stage geometry (floor + distant twilight backdrop wall)
    {
        std::vector<StageVertex> verts;
        std::vector<uint32_t> inds;
        auto pushQuad = [&](const StageVertex& a, const StageVertex& b,
                            const StageVertex& c, const StageVertex& d) {
            const uint32_t base = static_cast<uint32_t>(verts.size());
            verts.push_back(a); verts.push_back(b); verts.push_back(c); verts.push_back(d);
            inds.push_back(base + 0u); inds.push_back(base + 2u); inds.push_back(base + 1u);
            inds.push_back(base + 1u); inds.push_back(base + 2u); inds.push_back(base + 3u);
        };
        // Floor plane: x in [-180, 180], z in [-72, 110], y = 0, UV maps to BG2 rows [74, 152]
        pushQuad(
            {-180.0f, 0.0f, -72.0f, 0.0f, 1.0f, 0.0f,   0.0f,  74.0f, 0.0f},
            { 180.0f, 0.0f, -72.0f, 0.0f, 1.0f, 0.0f, 255.0f,  74.0f, 0.0f},
            {-180.0f, 0.0f, 110.0f, 0.0f, 1.0f, 0.0f,   0.0f, 152.0f, 0.0f},
            { 180.0f, 0.0f, 110.0f, 0.0f, 1.0f, 0.0f, 255.0f, 152.0f, 0.0f});
        // Backdrop wall: x in [-220, 220], y in [0, 155], z = -72, UV maps to BG2 rows [8, 74]
        pushQuad(
            {-220.0f, 155.0f, -72.0f, 0.0f, 0.0f, 1.0f,   0.0f,  8.0f, 1.0f},
            { 220.0f, 155.0f, -72.0f, 0.0f, 0.0f, 1.0f, 255.0f,  8.0f, 1.0f},
            {-220.0f,   0.0f, -72.0f, 0.0f, 0.0f, 1.0f,   0.0f, 74.0f, 1.0f},
            { 220.0f,   0.0f, -72.0f, 0.0f, 0.0f, 1.0f, 255.0f, 74.0f, 1.0f});

        stageIdxCount_ = static_cast<uint32_t>(inds.size());
        stageVbo_ = gfx_wgpu::Buffer::create(device, {verts.size() * sizeof(StageVertex), wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "battle_stage_vbo"});
        stageIbo_ = gfx_wgpu::Buffer::create(device, {inds.size() * sizeof(uint32_t), wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst, "battle_stage_ibo"});
        stageVbo_.upload(q, verts.data(), verts.size() * sizeof(StageVertex));
        stageIbo_.upload(q, inds.data(), inds.size() * sizeof(uint32_t));
    }

    // 4. Static particle seed buffer (48 particles * 6 identical vertices per quad)
    {
        std::vector<float> seeds;
        seeds.reserve(kParticleCount * 6u * 4u);
        auto hashf = [](uint32_t n) {
            n = (n << 13u) ^ n;
            return 1.0f - static_cast<float>((n * (n * n * 15731u + 789221u) + 1376312589u) & 0x7FFFFFFFu) / 1073741824.0f;
        };
        for (uint32_t i = 0; i < kParticleCount; ++i) {
            const float sx = std::fabs(hashf(i * 17u + 1u));
            const float sy = std::fabs(hashf(i * 31u + 2u));
            const float sz = std::fabs(hashf(i * 47u + 3u));
            const float sw = std::fabs(hashf(i * 71u + 4u));
            for (uint32_t v = 0; v < 6u; ++v) {
                seeds.push_back(sx);
                seeds.push_back(sy);
                seeds.push_back(sz);
                seeds.push_back(sw);
            }
        }
        particleVbo_ = gfx_wgpu::Buffer::create(device, {seeds.size() * sizeof(float), wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "battle_particles_vbo"});
        particleVbo_.upload(q, seeds.data(), seeds.size() * sizeof(float));
    }

    // 5. Uniform buffers
    shadowUbo_       = gfx_wgpu::Buffer::create(device, {64u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_shadow_ubo"});
    stageUbo_        = gfx_wgpu::Buffer::create(device, {512u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_stage_ubo"});
    actorUbo_        = gfx_wgpu::Buffer::create(device, {512u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_actor_ubo"});
    blobVertUbo_     = gfx_wgpu::Buffer::create(device, {64u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_blob_v_ubo"});
    blobFragUbo_     = gfx_wgpu::Buffer::create(device, {704u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_blob_f_ubo"});
    shaftVertUbo_    = gfx_wgpu::Buffer::create(device, {kMaxShafts * kShaftUboStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_shaft_v_ubo"});
    shaftFragUbo_    = gfx_wgpu::Buffer::create(device, {kMaxShafts * kShaftUboStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_shaft_f_ubo"});
    particleVertUbo_ = gfx_wgpu::Buffer::create(device, {176u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_part_v_ubo"});
    particleFragUbo_ = gfx_wgpu::Buffer::create(device, {512u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_part_f_ubo"});
    spellVertUbo_    = gfx_wgpu::Buffer::create(device, {208u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_spell_v_ubo"});
    spellFragUbo_    = gfx_wgpu::Buffer::create(device, {128u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_spell_f_ubo"});
    frostFragUbo_    = gfx_wgpu::Buffer::create(device, {48u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_frost_f_ubo"});
    glowFragUbo_     = gfx_wgpu::Buffer::create(device, {1056u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_glow_f_ubo"});
    postUbo_         = gfx_wgpu::Buffer::create(device, {64u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "battle_post_ubo"});

    // 6. Compile shaders
    wgpu::ShaderModule shadowMod    = compileWgsl(device, kBattleShadowWgsl, "battle_shadow_wgsl");
    wgpu::ShaderModule stageMod     = compileWgsl(device, kBattleStageWgsl, "battle_stage_wgsl");
    wgpu::ShaderModule actorMod     = compileWgsl(device, kBattleActorWgsl, "battle_actor_wgsl");
    wgpu::ShaderModule fsVertMod    = compileWgsl(device, shaders.fullscreenVert, "common_fullscreen_vert");
    wgpu::ShaderModule blobVMod     = compileWgsl(device, shaders.blobVert, "battle_blob_vert");
    wgpu::ShaderModule blobFMod     = compileWgsl(device, shaders.blobFrag, "battle_blob_frag");
    wgpu::ShaderModule shaftVMod    = compileWgsl(device, shaders.shaftVert, "battle_shaft_vert");
    wgpu::ShaderModule shaftFMod    = compileWgsl(device, shaders.shaftFrag, "battle_shaft_frag");
    wgpu::ShaderModule partVMod     = compileWgsl(device, shaders.particleVert, "battle_particle_vert");
    wgpu::ShaderModule partFMod     = compileWgsl(device, shaders.particleFrag, "battle_particle_frag");
    wgpu::ShaderModule spellVMod    = compileWgsl(device, shaders.spellVert, "battle_spell_vert");
    wgpu::ShaderModule spellFMod    = compileWgsl(device, shaders.spellElementalFrag, "battle_spell_elem_frag");
    wgpu::ShaderModule frostFMod    = compileWgsl(device, shaders.frostFrag, "battle_frost_frag");
    wgpu::ShaderModule glowFMod     = compileWgsl(device, shaders.glowFrag, "fx_glow_frag");
    postMod_                        = compileWgsl(device, kBattlePostUiWgsl, "battle_post_ui_wgsl");

    if (!shadowMod || !stageMod || !actorMod || !fsVertMod || !blobVMod || !blobFMod ||
        !shaftVMod || !shaftFMod || !partVMod || !partFMod || !spellVMod || !spellFMod ||
        !frostFMod || !glowFMod || !postMod_) {
        std::fprintf(stderr, "[battle_renderer] Missing required WGSL shader module\n");
        return false;
    }

    wgpu::BindGroupLayoutDescriptor emptyBgld{};
    emptyBgld.entryCount = 0;
    wgpu::BindGroupLayout emptyBgl = device.CreateBindGroupLayout(&emptyBgld);
    wgpu::BindGroupDescriptor emptyBgd{};
    emptyBgd.layout = emptyBgl;
    emptyBgd.entryCount = 0;
    emptyBg_ = device.CreateBindGroup(&emptyBgd);

    // 7. Shadow pipeline
    {
        wgpu::BindGroupLayoutEntry e{};
        setBufEntry(e, 0, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = 1; bgld.entries = &e;
        shadowBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &shadowBgl_;
        wgpu::VertexAttribute attr{};
        attr.format = wgpu::VertexFormat::Float32x3; attr.offset = 0; attr.shaderLocation = 0;
        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(StageVertex); vbl.attributeCount = 1; vbl.attributes = &attr;
        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;
        ds.depthBias = 2; ds.depthBiasSlopeScale = 1.5f;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = shadowMod; rpd.vertex.entryPoint = "vs_main";
        rpd.vertex.bufferCount = 1; rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.depthStencil = &ds;
        shadowPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 8. Stage MRT pipeline (3 color targets: hdrColor_, normalBuf_, depthColor_)
    {
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        setBufEntry(e[0], 0, wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Depth);
        setSampEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Comparison);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        stageBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &stageBgl_;
        std::array<wgpu::VertexAttribute, 4> attrs{};
        attrs[0].format = wgpu::VertexFormat::Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = wgpu::VertexFormat::Float32x3; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        attrs[2].format = wgpu::VertexFormat::Float32x2; attrs[2].offset = 24; attrs[2].shaderLocation = 2;
        attrs[3].format = wgpu::VertexFormat::Float32;   attrs[3].offset = 32; attrs[3].shaderLocation = 3;
        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(StageVertex); vbl.attributeCount = attrs.size(); vbl.attributes = attrs.data();

        std::array<wgpu::ColorTargetState, 3> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;
        targets[2].format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{};
        fs.module = stageMod; fs.entryPoint = "fs_main";
        fs.targetCount = targets.size(); fs.targets = targets.data();
        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = stageMod; rpd.vertex.entryPoint = "vs_main";
        rpd.vertex.bufferCount = 1; rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs; rpd.depthStencil = &ds;
        stagePipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 9. Actor MRT pipeline (3 color targets: hdrColor_, normalBuf_, depthColor_)
    {
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        setBufEntry(e[0], 0, wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Depth);
        setSampEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Comparison);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        actorBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &actorBgl_;
        std::array<wgpu::VertexAttribute, 5> attrs{};
        attrs[0].format = wgpu::VertexFormat::Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = wgpu::VertexFormat::Float32x2; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        attrs[2].format = wgpu::VertexFormat::Float32;   attrs[2].offset = 20; attrs[2].shaderLocation = 2;
        attrs[3].format = wgpu::VertexFormat::Float32;   attrs[3].offset = 24; attrs[3].shaderLocation = 3;
        attrs[4].format = wgpu::VertexFormat::Float32;   attrs[4].offset = 28; attrs[4].shaderLocation = 4;
        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(ActorVertex); vbl.attributeCount = attrs.size(); vbl.attributes = attrs.data();

        std::array<wgpu::ColorTargetState, 3> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;
        targets[2].format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{};
        fs.module = actorMod; fs.entryPoint = "fs_main";
        fs.targetCount = targets.size(); fs.targets = targets.data();
        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = actorMod; rpd.vertex.entryPoint = "vs_main";
        rpd.vertex.bufferCount = 1; rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs; rpd.depthStencil = &ds;
        actorPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 10. Real Phase 3 battle_blob.{vert,frag}.wgsl pipeline
    {
        wgpu::BindGroupLayoutEntry e0{};
        setBufEntry(e0, 0, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b0{}; b0.entryCount = 1; b0.entries = &e0;
        blobBgl0_ = device.CreateBindGroupLayout(&b0);

        std::array<wgpu::BindGroupLayoutEntry, 9> e1{};
        setTexEntry(e1[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e1[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e1[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e1[3], 3, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e1[4], 4, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e1[5], 5, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e1[6], 6, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e1[7], 7, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e1[8], 8, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b1{}; b1.entryCount = e1.size(); b1.entries = e1.data();
        blobBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {blobBgl0_, blobBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();

        std::array<wgpu::VertexAttribute, 2> attrs{};
        attrs[0].format = wgpu::VertexFormat::Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = wgpu::VertexFormat::Float32x3; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(BlobVertex); vbl.attributeCount = attrs.size(); vbl.attributes = attrs.data();

        wgpu::BlendState blend{};
        blend.color.operation = wgpu::BlendOperation::Add;
        blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
        blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
        blend.alpha.operation = wgpu::BlendOperation::Add;
        blend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        blend.alpha.dstFactor = wgpu::BlendFactor::One;
        wgpu::ColorTargetState target{};
        target.format = wgpu::TextureFormat::RGBA16Float; target.blend = &blend;
        wgpu::FragmentState fs{};
        fs.module = blobFMod; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::False;
        ds.depthCompare = wgpu::CompareFunction::LessEqual;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = blobVMod; rpd.vertex.entryPoint = "main";
        rpd.vertex.bufferCount = 1; rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs; rpd.depthStencil = &ds;
        blobPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 11. Real Phase 3 battle_stage_shaft.{vert,frag}.wgsl pipeline (additive)
    {
        wgpu::BindGroupLayoutEntry e0{}; setBufEntry(e0, 0, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b0{}; b0.entryCount = 1; b0.entries = &e0;
        shaftBgl0_ = device.CreateBindGroupLayout(&b0);
        wgpu::BindGroupLayoutEntry e1{}; setBufEntry(e1, 0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b1{}; b1.entryCount = 1; b1.entries = &e1;
        shaftBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {shaftBgl0_, shaftBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();

        wgpu::BlendState blend{};
        blend.color.operation = wgpu::BlendOperation::Add;
        blend.color.srcFactor = wgpu::BlendFactor::One;
        blend.color.dstFactor = wgpu::BlendFactor::One;
        blend.alpha.operation = wgpu::BlendOperation::Add;
        blend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        blend.alpha.dstFactor = wgpu::BlendFactor::One;
        wgpu::ColorTargetState target{}; target.format = wgpu::TextureFormat::RGBA16Float; target.blend = &blend;
        wgpu::FragmentState fs{}; fs.module = shaftFMod; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::False;
        ds.depthCompare = wgpu::CompareFunction::LessEqual;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = shaftVMod; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs; rpd.depthStencil = &ds;
        shaftPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 12. Real Phase 3 battle_particle.{vert,frag}.wgsl pipeline (additive)
    {
        wgpu::BindGroupLayoutEntry e0{}; setBufEntry(e0, 0, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b0{}; b0.entryCount = 1; b0.entries = &e0;
        particleBgl0_ = device.CreateBindGroupLayout(&b0);

        std::array<wgpu::BindGroupLayoutEntry, 3> e1{};
        setTexEntry(e1[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e1[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e1[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b1{}; b1.entryCount = e1.size(); b1.entries = e1.data();
        particleBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {particleBgl0_, particleBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();

        wgpu::VertexAttribute attr{};
        attr.format = wgpu::VertexFormat::Float32x4; attr.offset = 0; attr.shaderLocation = 0;
        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = 16u; vbl.attributeCount = 1; vbl.attributes = &attr;

        wgpu::BlendState blend{};
        blend.color.operation = wgpu::BlendOperation::Add;
        blend.color.srcFactor = wgpu::BlendFactor::One;
        blend.color.dstFactor = wgpu::BlendFactor::One;
        blend.alpha.operation = wgpu::BlendOperation::Add;
        blend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        blend.alpha.dstFactor = wgpu::BlendFactor::One;
        wgpu::ColorTargetState target{}; target.format = wgpu::TextureFormat::RGBA16Float; target.blend = &blend;
        wgpu::FragmentState fs{}; fs.module = partFMod; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::False;
        ds.depthCompare = wgpu::CompareFunction::LessEqual;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = partVMod; rpd.vertex.entryPoint = "main";
        rpd.vertex.bufferCount = 1; rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs; rpd.depthStencil = &ds;
        particlePipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 13. Real Phase 3 battle_spell.vert + battle_spell_elemental.frag pipeline (MRT: hdrColor_, focusBuf_)
    {
        wgpu::BindGroupLayoutEntry e0{}; setBufEntry(e0, 0, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b0{}; b0.entryCount = 1; b0.entries = &e0;
        spellBgl0_ = device.CreateBindGroupLayout(&b0);

        std::array<wgpu::BindGroupLayoutEntry, 3> e1{};
        setTexEntry(e1[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e1[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e1[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b1{}; b1.entryCount = e1.size(); b1.entries = e1.data();
        spellBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {spellBgl0_, spellBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();

        wgpu::BlendState blend{};
        blend.color.operation = wgpu::BlendOperation::Add;
        blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
        blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
        blend.alpha.operation = wgpu::BlendOperation::Add;
        blend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        blend.alpha.dstFactor = wgpu::BlendFactor::One;
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float; targets[0].blend = &blend;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;

        wgpu::FragmentState fs{};
        fs.module = spellFMod; fs.entryPoint = "main";
        fs.targetCount = targets.size(); fs.targets = targets.data();

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = spellVMod; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        spellPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 14. Real Phase 3 battle_frost.frag pipeline (constant additive crystalline shimmer)
    {
        wgpu::BindGroupLayoutEntry e1{}; setBufEntry(e1, 0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b1{}; b1.entryCount = 1; b1.entries = &e1;
        frostBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl, frostBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();

        wgpu::BlendState blend{};
        blend.color.operation = wgpu::BlendOperation::Add;
        blend.color.srcFactor = wgpu::BlendFactor::Constant;
        blend.color.dstFactor = wgpu::BlendFactor::One;
        blend.alpha.operation = wgpu::BlendOperation::Add;
        blend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        blend.alpha.dstFactor = wgpu::BlendFactor::One;
        wgpu::ColorTargetState target{}; target.format = wgpu::TextureFormat::RGBA16Float; target.blend = &blend;
        wgpu::FragmentState fs{}; fs.module = frostFMod; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        frostPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 15. Real Phase 3 fx_glow.frag pipeline (depth-aware additive glow)
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> e1{};
        setTexEntry(e1[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e1[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e1[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b1{}; b1.entryCount = e1.size(); b1.entries = e1.data();
        glowBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl, glowBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();

        wgpu::BlendState blend{};
        blend.color.operation = wgpu::BlendOperation::Add;
        blend.color.srcFactor = wgpu::BlendFactor::One;
        blend.color.dstFactor = wgpu::BlendFactor::One;
        blend.alpha.operation = wgpu::BlendOperation::Add;
        blend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        blend.alpha.dstFactor = wgpu::BlendFactor::One;
        wgpu::ColorTargetState target{}; target.format = wgpu::TextureFormat::RGBA16Float; target.blend = &blend;
        wgpu::FragmentState fs{}; fs.module = glowFMod; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        glowPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 16. Post + crisp BG3 UI overlay pipeline
    {
        std::array<wgpu::BindGroupLayoutEntry, 7> e{};
        setBufEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Depth);
        setSampEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[5], 5, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[6], 6, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        postBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = 1; pld.bindGroupLayouts = &postBgl_;
        postLayout_ = device.CreatePipelineLayout(&pld);
    }
    wgpu::RenderPipeline p = getOrCreatePostPipeline(device, targetFormat);
    (void)p;

    // Pre-create static bind groups (shadow, blob0, shafts[0..3], particle0/1, spell0/1, frost1, glow1).
    {
        wgpu::BindGroupEntry be{};
        be.binding = 0; be.buffer = shadowUbo_.handle(); be.size = 64u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = shadowBgl_; bgd.entryCount = 1; bgd.entries = &be;
        shadowBg_ = device.CreateBindGroup(&bgd);
        ++bgCreateCount_;
    }
    {
        wgpu::BindGroupEntry e0{}; e0.binding = 0; e0.buffer = blobVertUbo_.handle(); e0.size = 64u;
        wgpu::BindGroupDescriptor bd0{}; bd0.layout = blobBgl0_; bd0.entryCount = 1; bd0.entries = &e0;
        blobBg0_ = device.CreateBindGroup(&bd0);
        ++bgCreateCount_;
    }
    for (uint32_t i = 0; i < kMaxShafts; ++i) {
        const uint64_t off = static_cast<uint64_t>(i) * kShaftUboStride;
        wgpu::BindGroupEntry e0{}; e0.binding = 0; e0.buffer = shaftVertUbo_.handle(); e0.offset = off; e0.size = 112u;
        wgpu::BindGroupDescriptor bd0{}; bd0.layout = shaftBgl0_; bd0.entryCount = 1; bd0.entries = &e0;
        shaftBg0_[i] = device.CreateBindGroup(&bd0);
        ++bgCreateCount_;

        wgpu::BindGroupEntry e1{}; e1.binding = 0; e1.buffer = shaftFragUbo_.handle(); e1.offset = off; e1.size = 16u;
        wgpu::BindGroupDescriptor bd1{}; bd1.layout = shaftBgl1_; bd1.entryCount = 1; bd1.entries = &e1;
        shaftBg1_[i] = device.CreateBindGroup(&bd1);
        ++bgCreateCount_;
    }
    {
        wgpu::BindGroupEntry e0{}; e0.binding = 0; e0.buffer = particleVertUbo_.handle(); e0.size = 176u;
        wgpu::BindGroupDescriptor bd0{}; bd0.layout = particleBgl0_; bd0.entryCount = 1; bd0.entries = &e0;
        particleBg0_ = device.CreateBindGroup(&bd0);
        ++bgCreateCount_;

        std::array<wgpu::BindGroupEntry, 3> e1{};
        e1[0].binding = 0; e1[0].textureView = dummyRgba8_.defaultView();
        e1[1].binding = 1; e1[1].sampler = linearClampSampler_;
        e1[2].binding = 2; e1[2].buffer = particleFragUbo_.handle(); e1[2].size = 512u;
        wgpu::BindGroupDescriptor bd1{}; bd1.layout = particleBgl1_; bd1.entryCount = e1.size(); bd1.entries = e1.data();
        particleBg1_ = device.CreateBindGroup(&bd1);
        ++bgCreateCount_;
    }
    {
        wgpu::BindGroupEntry e0{}; e0.binding = 0; e0.buffer = spellVertUbo_.handle(); e0.size = 208u;
        wgpu::BindGroupDescriptor bd0{}; bd0.layout = spellBgl0_; bd0.entryCount = 1; bd0.entries = &e0;
        spellBg0_ = device.CreateBindGroup(&bd0);
        ++bgCreateCount_;

        std::array<wgpu::BindGroupEntry, 3> e1{};
        e1[0].binding = 0; e1[0].textureView = sceneCopy_.defaultView();
        e1[1].binding = 1; e1[1].sampler = linearClampSampler_;
        e1[2].binding = 2; e1[2].buffer = spellFragUbo_.handle(); e1[2].size = 128u;
        wgpu::BindGroupDescriptor bd1{}; bd1.layout = spellBgl1_; bd1.entryCount = e1.size(); bd1.entries = e1.data();
        spellBg1_ = device.CreateBindGroup(&bd1);
        ++bgCreateCount_;
    }
    {
        wgpu::BindGroupEntry fe1{}; fe1.binding = 0; fe1.buffer = frostFragUbo_.handle(); fe1.size = 48u;
        wgpu::BindGroupDescriptor fbd1{}; fbd1.layout = frostBgl1_; fbd1.entryCount = 1; fbd1.entries = &fe1;
        frostBg1_ = device.CreateBindGroup(&fbd1);
        ++bgCreateCount_;
    }
    {
        std::array<wgpu::BindGroupEntry, 3> e1{};
        e1[0].binding = 0; e1[0].textureView = depthColor_.defaultView();
        e1[1].binding = 1; e1[1].sampler = linearClampSampler_;
        e1[2].binding = 2; e1[2].buffer = glowFragUbo_.handle(); e1[2].size = 1056u;
        wgpu::BindGroupDescriptor bd1{}; bd1.layout = glowBgl1_; bd1.entryCount = e1.size(); bd1.entries = e1.data();
        glowBg1_ = device.CreateBindGroup(&bd1);
        ++bgCreateCount_;
    }

    ready_ = (shadowPipe_ && stagePipe_ && actorPipe_ && blobPipe_ && shaftPipe_ &&
              particlePipe_ && spellPipe_ && frostPipe_ && glowPipe_ && !postPipes_.empty());
    return ready_;
}

wgpu::RenderPipeline BattleRenderer::getOrCreatePostPipeline(const wgpu::Device& device,
                                                             wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = postPipes_.find(key);
    if (it != postPipes_.end()) return it->second;

    wgpu::ColorTargetState target{};
    target.format = targetFormat;
    wgpu::FragmentState fs{};
    fs.module = postMod_; fs.entryPoint = "fs_main"; fs.targetCount = 1; fs.targets = &target;

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = postLayout_;
    rpd.vertex.module = postMod_; rpd.vertex.entryPoint = "vs_main";
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;
    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    ++pipeCreateCount_;
    postPipes_[key] = pipe;
    return pipe;
}

void BattleRenderer::render(const wgpu::Device& device,
                            const wgpu::Queue& queue,
                            const wgpu::CommandEncoder& encoder,
                            const SnesGpuState& snesGpu,
                            const ff6::BattleSceneState& battle,
                            const BattleRenderParams& params,
                            const wgpu::TextureView& targetView,
                            wgpu::TextureFormat targetFormat,
                            uint32_t outW,
                            uint32_t outH) {
    if (!ready_) return;
    (void)outW;
    (void)outH;

    const auto& cam = params.camera;
    const uint32_t battleH = std::min(
        renderH_,
        static_cast<uint32_t>(std::max(1.0f, static_cast<float>(battle.fieldBottom) / 224.0f * static_cast<float>(renderH_))));

    // Build dynamic actor quads & ground contact blob quads
    std::vector<ActorVertex> actorVerts;
    std::vector<uint32_t> actorInds;
    std::vector<BlobVertex> blobVerts;
    actorVerts.reserve(battle.actors.size() * 4u);
    actorInds.reserve(battle.actors.size() * 6u);
    blobVerts.reserve(battle.actors.size() * 6u);

    for (const auto& a : battle.actors) {
        const float hw = a.width * 0.5f;
        const float x0 = a.worldPos[0] - hw;
        const float x1 = a.worldPos[0] + hw;
        const float y0 = a.worldPos[1];
        const float y1 = a.worldPos[1] + a.height;
        const float z = a.worldPos[2];
        const float u0 = a.hflip ? 1.0f : 0.0f;
        const float u1 = a.hflip ? 0.0f : 1.0f;
        const float v0 = a.vflip ? 1.0f : 0.0f;
        const float v1 = a.vflip ? 0.0f : 1.0f;
        const float flags = static_cast<float>((a.hflip ? 1 : 0) | (a.vflip ? 2 : 0) | (a.large ? 4 : 0));
        const uint32_t base = static_cast<uint32_t>(actorVerts.size());

        actorVerts.push_back({x0, y1, z, u0, v0, static_cast<float>(a.tile), static_cast<float>(a.palette), flags});
        actorVerts.push_back({x1, y1, z, u1, v0, static_cast<float>(a.tile), static_cast<float>(a.palette), flags});
        actorVerts.push_back({x0, y0, z, u0, v1, static_cast<float>(a.tile), static_cast<float>(a.palette), flags});
        actorVerts.push_back({x1, y0, z, u1, v1, static_cast<float>(a.tile), static_cast<float>(a.palette), flags});
        actorInds.push_back(base + 0u); actorInds.push_back(base + 2u); actorInds.push_back(base + 1u);
        actorInds.push_back(base + 1u); actorInds.push_back(base + 2u); actorInds.push_back(base + 3u);

        // Contact blob quad directly underneath actor on y = 0.25
        const float rx = a.width * 0.65f;
        const float rz = a.width * 0.42f;
        const float cx = a.worldPos[0];
        const float cz = a.worldPos[2];
        const float s = 0.68f;
        blobVerts.push_back({cx - rx, 0.25f, cz - rz, -1.0f, -1.0f, s});
        blobVerts.push_back({cx + rx, 0.25f, cz - rz,  1.0f, -1.0f, s});
        blobVerts.push_back({cx + rx, 0.25f, cz + rz,  1.0f,  1.0f, s});
        blobVerts.push_back({cx - rx, 0.25f, cz - rz, -1.0f, -1.0f, s});
        blobVerts.push_back({cx + rx, 0.25f, cz + rz,  1.0f,  1.0f, s});
        blobVerts.push_back({cx - rx, 0.25f, cz + rz, -1.0f,  1.0f, s});
    }

    if (!actorVerts.empty()) {
        const uint64_t vBytes = actorVerts.size() * sizeof(ActorVertex);
        const uint64_t iBytes = actorInds.size() * sizeof(uint32_t);
        if (vBytes > actorVboCap_) {
            actorVboCap_ = std::max<uint64_t>(vBytes, 4096u);
            actorVbo_ = gfx_wgpu::Buffer::create(device, {actorVboCap_, wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "battle_actor_vbo"});
        }
        if (iBytes > actorIboCap_) {
            actorIboCap_ = std::max<uint64_t>(iBytes, 1024u);
            actorIbo_ = gfx_wgpu::Buffer::create(device, {actorIboCap_, wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst, "battle_actor_ibo"});
        }
        actorVbo_.upload(queue, actorVerts.data(), vBytes);
        actorIbo_.upload(queue, actorInds.data(), iBytes);
    }

    if (!blobVerts.empty()) {
        const uint64_t bBytes = blobVerts.size() * sizeof(BlobVertex);
        if (bBytes > blobVboCap_) {
            blobVboCap_ = std::max<uint64_t>(bBytes, 4096u);
            blobVbo_ = gfx_wgpu::Buffer::create(device, {blobVboCap_, wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "battle_blob_vbo"});
        }
        blobVbo_.upload(queue, blobVerts.data(), bBytes);
    }

    float sunDir[3] = {-0.45f, 0.72f, 0.52f};
    normalize3(sunDir);
    const uint32_t numLights = std::min(static_cast<uint32_t>(battle.lights.size()), 8u);

    // Lazily rebuild SNES-dependent bind groups only when SnesGpuState texture handle changes.
    const WGPUTexture snesKey = snesGpu.snesMemory().handle().Get();
    if (!stageBg_ || !actorBg_ || !blobBg1_ || !postBg_ || cachedSnesKey_ != snesKey) {
        {
            std::array<wgpu::BindGroupEntry, 5> sbe{};
            sbe[0].binding = 0; sbe[0].buffer = stageUbo_.handle(); sbe[0].size = 512u;
            sbe[1].binding = 1; sbe[1].textureView = snesGpu.snesMemory().defaultView();
            sbe[2].binding = 2; sbe[2].textureView = snesGpu.cgram().defaultView();
            sbe[3].binding = 3; sbe[3].textureView = shadowDepth_.defaultView();
            sbe[4].binding = 4; sbe[4].sampler = shadowCmpSampler_;
            wgpu::BindGroupDescriptor sbgd{}; sbgd.layout = stageBgl_; sbgd.entryCount = sbe.size(); sbgd.entries = sbe.data();
            stageBg_ = device.CreateBindGroup(&sbgd);
            ++bgCreateCount_;
        }
        {
            std::array<wgpu::BindGroupEntry, 5> abe{};
            abe[0].binding = 0; abe[0].buffer = actorUbo_.handle(); abe[0].size = 512u;
            abe[1].binding = 1; abe[1].textureView = snesGpu.snesMemory().defaultView();
            abe[2].binding = 2; abe[2].textureView = snesGpu.cgram().defaultView();
            abe[3].binding = 3; abe[3].textureView = shadowDepth_.defaultView();
            abe[4].binding = 4; abe[4].sampler = shadowCmpSampler_;
            wgpu::BindGroupDescriptor abgd{}; abgd.layout = actorBgl_; abgd.entryCount = abe.size(); abgd.entries = abe.data();
            actorBg_ = device.CreateBindGroup(&abgd);
            ++bgCreateCount_;
        }
        {
            std::array<wgpu::BindGroupEntry, 9> e1{};
            e1[0].binding = 0; e1[0].textureView = snesGpu.snesMemory().defaultView();
            e1[1].binding = 1; e1[1].textureView = snesGpu.cgram().defaultView();
            e1[2].binding = 2; e1[2].textureView = snesGpu.oam().defaultView();
            e1[3].binding = 3; e1[3].textureView = snesGpu.oamHi().defaultView();
            e1[4].binding = 4; e1[4].textureView = dummyRgba8_.defaultView();
            e1[5].binding = 5; e1[5].sampler = linearClampSampler_;
            e1[6].binding = 6; e1[6].textureView = dummyRgba8_.defaultView();
            e1[7].binding = 7; e1[7].sampler = linearClampSampler_;
            e1[8].binding = 8; e1[8].buffer = blobFragUbo_.handle(); e1[8].size = 704u;
            wgpu::BindGroupDescriptor bd1{}; bd1.layout = blobBgl1_; bd1.entryCount = e1.size(); bd1.entries = e1.data();
            blobBg1_ = device.CreateBindGroup(&bd1);
            ++bgCreateCount_;
        }
        {
            std::array<wgpu::BindGroupEntry, 7> be{};
            be[0].binding = 0; be[0].buffer = postUbo_.handle(); be[0].size = 48u;
            be[1].binding = 1; be[1].textureView = hdrColor_.defaultView();
            be[2].binding = 2; be[2].textureView = sceneDepth_.defaultView();
            be[3].binding = 3; be[3].sampler = linearClampSampler_;
            be[4].binding = 4; be[4].textureView = snesGpu.snesMemory().defaultView();
            be[5].binding = 5; be[5].textureView = snesGpu.cgram().defaultView();
            be[6].binding = 6; be[6].textureView = snesGpu.uiOverlay().defaultView();
            wgpu::BindGroupDescriptor bgd{}; bgd.layout = postBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
            postBg_ = device.CreateBindGroup(&bgd);
            ++bgCreateCount_;
        }
        cachedSnesKey_ = snesKey;
    }

    // Pass 1: Shadow Map
    {
        shadowUbo_.upload(queue, cam.lightVPShadow, 64u);

        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = shadowDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;
        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = 0; rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(shadowPipe_);
        pass.SetBindGroup(0, shadowBg_);
        pass.SetVertexBuffer(0, stageVbo_.handle(), 0, stageVbo_.size());
        pass.SetIndexBuffer(stageIbo_.handle(), wgpu::IndexFormat::Uint32, 0, stageIbo_.size());
        pass.DrawIndexed(stageIdxCount_);
        pass.End();
    }

    // Upload Stage & Actor UBOs
    {
        std::array<uint8_t, 512> su{};
        putMat4(su, 0, cam.viewProj);
        putMat4(su, 64, cam.lightVPShadow);
        putVec3(su, 128, sunDir[0], sunDir[1], sunDir[2]);
        putU32(su, 140, battle.bg2TilemapAdr);
        putVec3(su, 144, 0.95f, 0.92f, 1.05f);
        putU32(su, 156, battle.bg2CharBase);
        putVec3(su, 160, 0.28f, 0.34f, 0.52f);
        putF32(su, 172, static_cast<float>(battle.fieldTop));
        putVec3(su, 176, 0.16f, 0.18f, 0.28f);
        putF32(su, 188, static_cast<float>(battle.fieldBottom));
        putVec3(su, 192, 0.08f, 0.10f, 0.20f);
        putF32(su, 204, static_cast<float>(battle.horizonRow));
        putVec3(su, 208, cam.eye[0], cam.eye[1], cam.eye[2]);
        putU32(su, 220, numLights);
        for (uint32_t i = 0; i < numLights; ++i) {
            std::memcpy(su.data() + 224 + i * 16, battle.lights[i].posRadius, 16);
            std::memcpy(su.data() + 352 + i * 16, battle.lights[i].colorIntensity, 16);
        }
        stageUbo_.upload(queue, su.data(), su.size());

        std::array<uint8_t, 512> au{};
        putMat4(au, 0, cam.viewProj);
        putMat4(au, 64, cam.lightVPShadow);
        putVec3(au, 128, sunDir[0], sunDir[1], sunDir[2]);
        putU32(au, 140, battle.objTileBase1);
        putVec3(au, 144, 0.95f, 0.92f, 1.05f);
        putU32(au, 156, numLights);
        putVec3(au, 160, 0.32f, 0.36f, 0.52f);
        for (uint32_t i = 0; i < numLights; ++i) {
            std::memcpy(au.data() + 176 + i * 16, battle.lights[i].posRadius, 16);
            std::memcpy(au.data() + 304 + i * 16, battle.lights[i].colorIntensity, 16);
        }
        actorUbo_.upload(queue, au.data(), au.size());
    }

    // Pass 2: MRT Stage + Backdrop + 3D Actor cards
    {
        std::array<wgpu::RenderPassColorAttachment, 3> cas{};
        cas[0].view = hdrColor_.defaultView(); cas[0].loadOp = wgpu::LoadOp::Clear; cas[0].storeOp = wgpu::StoreOp::Store;
        cas[0].clearValue = {0.06, 0.08, 0.16, 1.0};
        cas[1].view = normalBuf_.defaultView(); cas[1].loadOp = wgpu::LoadOp::Clear; cas[1].storeOp = wgpu::StoreOp::Store;
        cas[1].clearValue = {0.5, 1.0, 0.5, 1.0};
        cas[2].view = depthColor_.defaultView(); cas[2].loadOp = wgpu::LoadOp::Clear; cas[2].storeOp = wgpu::StoreOp::Store;
        cas[2].clearValue = {1.0, 0.0, 0.0, 1.0};

        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = cas.size(); rpd.colorAttachments = cas.data();
        rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(stagePipe_);
        pass.SetBindGroup(0, stageBg_);
        pass.SetVertexBuffer(0, stageVbo_.handle(), 0, stageVbo_.size());
        pass.SetIndexBuffer(stageIbo_.handle(), wgpu::IndexFormat::Uint32, 0, stageIbo_.size());
        pass.DrawIndexed(stageIdxCount_);

        if (!actorInds.empty()) {
            pass.SetPipeline(actorPipe_);
            pass.SetBindGroup(0, actorBg_);
            pass.SetVertexBuffer(0, actorVbo_.handle(), 0, actorVerts.size() * sizeof(ActorVertex));
            pass.SetIndexBuffer(actorIbo_.handle(), wgpu::IndexFormat::Uint32, 0, actorInds.size() * sizeof(uint32_t));
            pass.DrawIndexed(static_cast<uint32_t>(actorInds.size()));
        }
        pass.End();
    }

    // Pass 3: Real Phase 3 battle_blob.{vert,frag}.wgsl contact shadows
    if (params.enableBlobs && !blobVerts.empty()) {
        blobVertUbo_.upload(queue, cam.viewProj, 64u);
        std::array<uint8_t, 704> bf{};
        putMat4(bf, 0, cam.viewProj);
        putVec2(bf, 64, 2.0f / 256.0f, -2.0f / 224.0f);
        putVec2(bf, 72, -1.0f, 1.0f);
        putI32(bf, 520, battle.fieldTop);
        putI32(bf, 524, battle.fieldBottom);
        putI32(bf, 528, battle.horizonRow);
        putI32(bf, 672, -1); // uSkyPal = -1 disables sky-pixel discard
        blobFragUbo_.upload(queue, bf.data(), bf.size());

        wgpu::RenderPassColorAttachment ca{};
        ca.view = hdrColor_.defaultView(); ca.loadOp = wgpu::LoadOp::Load; ca.storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView(); da.depthLoadOp = wgpu::LoadOp::Load; da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca; rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(blobPipe_);
        pass.SetBindGroup(0, blobBg0_);
        pass.SetBindGroup(1, blobBg1_);
        pass.SetVertexBuffer(0, blobVbo_.handle(), 0, blobVerts.size() * sizeof(BlobVertex));
        pass.Draw(static_cast<uint32_t>(blobVerts.size()));
        pass.End();
    }

    // Pass 4: Real Phase 3 battle_stage_shaft.{vert,frag}.wgsl volumetric light shafts
    const uint32_t shaftCount = params.enableShafts ? std::min(static_cast<uint32_t>(params.shafts.size()), kMaxShafts) : 0u;
    if (shaftCount > 0u) {
        wgpu::RenderPassColorAttachment ca{};
        ca.view = hdrColor_.defaultView(); ca.loadOp = wgpu::LoadOp::Load; ca.storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView(); da.depthLoadOp = wgpu::LoadOp::Load; da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca; rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetScissorRect(0, 0, renderW_, battleH);
        pass.SetPipeline(shaftPipe_);
        for (uint32_t i = 0; i < shaftCount; ++i) {
            const auto& sh = params.shafts[i];
            const uint64_t off = static_cast<uint64_t>(i) * kShaftUboStride;
            std::array<uint8_t, 112> sv{};
            putMat4(sv, 0, cam.viewProj);
            putVec3(sv, 64, sh.source[0], sh.source[1], sh.source[2]);
            putVec3(sv, 80, sh.end[0], sh.end[1], sh.end[2]);
            putVec3(sv, 96, cam.camRight[0], cam.camRight[1], cam.camRight[2]);
            shaftVertUbo_.upload(queue, sv.data(), sv.size(), off);

            std::array<uint8_t, 16> sf{};
            putVec3(sf, 0, sh.color[0], sh.color[1], sh.color[2]);
            shaftFragUbo_.upload(queue, sf.data(), sf.size(), off);

            pass.SetBindGroup(0, shaftBg0_[i]);
            pass.SetBindGroup(1, shaftBg1_[i]);
            pass.Draw(6u);
        }
        pass.End();
    }

    // Pass 5: Real Phase 3 battle_particle.{vert,frag}.wgsl ambient motes / snow
    if (params.enableParticles) {
        std::array<uint8_t, 176> pv{};
        putMat4(pv, 0, cam.viewProj);
        putVec3(pv, 64, cam.camRight[0], cam.camRight[1], cam.camRight[2]);
        putVec3(pv, 80, cam.camUp[0], cam.camUp[1], cam.camUp[2]);
        putVec3(pv, 96, -150.0f, 4.0f, -65.0f);  // uVolMin
        putVec3(pv, 112, 150.0f, 105.0f, 60.0f); // uVolMax
        putVec3(pv, 128, -0.05f, -0.14f, 0.02f); // uDrift
        putF32(pv, 140, params.time);
        putF32(pv, 144, 1.8f); // uSize
        putF32(pv, 148, 3.5f); // uWobble
        particleVertUbo_.upload(queue, pv.data(), pv.size());

        std::array<uint8_t, 512> pf{};
        putVec3(pf, 160, cam.eye[0], cam.eye[1], cam.eye[2]);
        putU32(pf, 200, numLights);
        putU32(pf, 204, 1u); // uLocalFxLights
        for (uint32_t i = 0; i < numLights; ++i) {
            std::memcpy(pf.data() + 208 + i * 16, battle.lights[i].posRadius, 16);
            std::memcpy(pf.data() + 336 + i * 16, battle.lights[i].colorIntensity, 16);
        }
        putVec3(pf, 464, params.particleColor[0], params.particleColor[1], params.particleColor[2]);
        putVec2(pf, 480, -10.0f, 0.0f); // uFieldEdge (strictly low < high for WGSL smoothstep)
        putF32(pf, 488, 0.65f);         // uLightResponse
        particleFragUbo_.upload(queue, pf.data(), pf.size());

        wgpu::RenderPassColorAttachment ca{};
        ca.view = hdrColor_.defaultView(); ca.loadOp = wgpu::LoadOp::Load; ca.storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView(); da.depthLoadOp = wgpu::LoadOp::Load; da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca; rpd.depthStencilAttachment = &da;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetScissorRect(0, 0, renderW_, battleH);
        pass.SetPipeline(particlePipe_);
        pass.SetBindGroup(0, particleBg0_);
        pass.SetBindGroup(1, particleBg1_);
        pass.SetVertexBuffer(0, particleVbo_.handle(), 0, particleVbo_.size());
        pass.Draw(kParticleCount * 6u);
        pass.End();
    }

    // Pass 6: Real Phase 3 battle_spell.vert + battle_spell_elemental.frag (+ optional battle_frost.frag)
    if (battle.spell.active) {
        wgpu::TexelCopyTextureInfo srcTex{}; srcTex.texture = hdrColor_.handle();
        wgpu::TexelCopyTextureInfo dstTex{}; dstTex.texture = sceneCopy_.handle();
        wgpu::Extent3D ext{renderW_, renderH_, 1u};
        encoder.CopyTextureToTexture(&srcTex, &dstTex, &ext);

        std::array<uint8_t, 208> sv{};
        setSpellCommonUniforms(sv, battle.spell);
        putVec3(sv, 112, battle.spell.anchorWorld[0], battle.spell.anchorWorld[1], battle.spell.anchorWorld[2]);
        putVec3(sv, 128, battle.spell.groundWorld[0], battle.spell.groundWorld[1], battle.spell.groundWorld[2]);
        putMat4(sv, 144, cam.viewProj);
        spellVertUbo_.upload(queue, sv.data(), sv.size());

        std::array<uint8_t, 128> sf{};
        std::memcpy(sf.data(), sv.data(), 100u);
        putI32(sf, 100, 0); // uInstantBeam
        putVec2(sf, 104, 1.0f, 0.0f);
        spellFragUbo_.upload(queue, sf.data(), sf.size());

        std::array<wgpu::RenderPassColorAttachment, 2> cas{};
        cas[0].view = hdrColor_.defaultView(); cas[0].loadOp = wgpu::LoadOp::Load; cas[0].storeOp = wgpu::StoreOp::Store;
        cas[1].view = focusBuf_.defaultView(); cas[1].loadOp = wgpu::LoadOp::Clear; cas[1].storeOp = wgpu::StoreOp::Store;
        cas[1].clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = cas.size(); rpd.colorAttachments = cas.data();

        uint32_t vCount = 6u, iCount = 1u;
        if (battle.spell.kind == 11) { vCount = 32u * 6u; iCount = 5u; }
        else if (battle.spell.kind == 10) { vCount = 72u; iCount = 8u; }
        else if (battle.spell.kind == 5) { vCount = 6u; iCount = 24u; }

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetScissorRect(0, 0, renderW_, battleH);
        pass.SetPipeline(spellPipe_);
        pass.SetBindGroup(0, spellBg0_);
        pass.SetBindGroup(1, spellBg1_);
        pass.Draw(vCount, iCount, 0u, 0u);
        pass.End();

        if (battle.spell.frostActive) {
            std::array<uint8_t, 48> ff{};
            putVec2(ff, 0, 2.0f / 256.0f, -2.0f / 224.0f);
            putVec2(ff, 8, -1.0f, 1.0f);
            putVec2(ff, 16, 0.0f, 0.0f);
            putF32(ff, 24, battle.spell.time + 0.5f);
            frostFragUbo_.upload(queue, ff.data(), ff.size());

            wgpu::RenderPassColorAttachment fca{};
            fca.view = hdrColor_.defaultView(); fca.loadOp = wgpu::LoadOp::Load; fca.storeOp = wgpu::StoreOp::Store;
            wgpu::RenderPassDescriptor frpd{}; frpd.colorAttachmentCount = 1; frpd.colorAttachments = &fca;

            auto fpass = encoder.BeginRenderPass(&frpd);
            fpass.SetScissorRect(0, 0, renderW_, battleH);
            fpass.SetPipeline(frostPipe_);
            wgpu::Color c{0.20, 0.34, 0.48, 1.0};
            fpass.SetBlendConstant(&c);
            fpass.SetBindGroup(0, emptyBg_);
            fpass.SetBindGroup(1, frostBg1_);
            fpass.Draw(3u);
            fpass.End();
        }
    }

    // Pass 7: Real Phase 3 fx_glow.frag.wgsl depth-aware additive glows
    const uint32_t glowCount = params.enableGlows ? std::min(static_cast<uint32_t>(params.glows.size()), 32u) : 0u;
    if (glowCount > 0u) {
        std::array<uint8_t, 1056> gf{};
        putF32(gf, 0, cam.nearZ);
        putF32(gf, 4, cam.farZ);
        putI32(gf, 8, static_cast<int32_t>(glowCount));
        for (uint32_t i = 0; i < glowCount; ++i) {
            const auto& g = params.glows[i];
            putVec4(gf, 16u + i * 16u, g.screenX, g.screenY, g.radiusPx, g.viewZ);
            putVec4(gf, 528u + i * 16u, g.color[0], g.color[1], g.color[2], g.depthTol);
        }
        glowFragUbo_.upload(queue, gf.data(), gf.size());

        wgpu::RenderPassColorAttachment ca{};
        ca.view = hdrColor_.defaultView(); ca.loadOp = wgpu::LoadOp::Load; ca.storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetScissorRect(0, 0, renderW_, battleH);
        pass.SetPipeline(glowPipe_);
        pass.SetBindGroup(0, emptyBg_);
        pass.SetBindGroup(1, glowBg1_);
        pass.Draw(3u);
        pass.End();
    }

    // Pass 8: Post-processing + crisp SNES BG3 ATB command panel overlay -> targetView
    {
        std::array<uint8_t, 48> pu{};
        putF32(pu, 0, 1.0f / static_cast<float>(renderW_));
        putF32(pu, 4, 1.0f / static_cast<float>(renderH_));
        putF32(pu, 8, cam.focalDepth);
        putF32(pu, 12, params.dofStrength);
        putF32(pu, 16, params.bloomStrength);
        putU32(pu, 20, battle.bg3TilemapAdr);
        putU32(pu, 24, battle.bg3CharBase);
        putU32(pu, 28, params.enableUiOverlay ? 1u : 0u);
        putF32(pu, 32, static_cast<float>(battle.fieldBottom));
        postUbo_.upload(queue, pu.data(), pu.size());

        wgpu::RenderPipeline pipe = getOrCreatePostPipeline(device, targetFormat);
        wgpu::RenderPassColorAttachment ca{};
        ca.view = targetView; ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(pipe);
        pass.SetBindGroup(0, postBg_);
        pass.Draw(3u);
        pass.End();
    }
}

}  // namespace render

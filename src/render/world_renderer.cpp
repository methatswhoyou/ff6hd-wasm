#include "world_renderer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace render {

namespace {

constexpr uint32_t kBlurUboStride = 256u;

// Inline 3D upright OAM sprite billboard shader in curved world space (3 sampled textures).
constexpr const char* kWorldSpriteWgsl = R"(
struct SpriteUbo {
    viewProj: mat4x4<f32>,
    bendCenter: vec2<f32>,
    curvature: f32,
    objTileBase1: u32,
    sunDir: vec3<f32>,
    worldPx: f32,
    sunColor: vec3<f32>,
    _pad0: f32,
    ambientColor: vec3<f32>,
    _pad1: f32,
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
    @location(0) uv: vec2<f32>,
    @location(1) tile: f32,
    @location(2) palette: f32,
    @location(3) flags: f32,
};

@group(0) @binding(0) var<uniform> ubo: SpriteUbo;
@group(0) @binding(1) var uSnesMemory: texture_2d<u32>;
@group(0) @binding(2) var uCgram: texture_2d<u32>;
@group(0) @binding(3) var uHeight: texture_2d<f32>;
@group(0) @binding(4) var uHeightSamp: sampler;

fn bendWorld(p: vec3<f32>) -> vec3<f32> {
    let d = p.xz - ubo.bendCenter;
    return vec3<f32>(p.x, p.y - ubo.curvature * dot(d, d), p.z);
}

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
    let h = textureSampleLevel(uHeight, uHeightSamp, v.pos.xz / ubo.worldPx, 0.0);
    let groundY = max(h.r + h.g, 0.0);
    let worldPos = vec3<f32>(v.pos.x, groundY + v.pos.y, v.pos.z);
    var clip = ubo.viewProj * vec4<f32>(bendWorld(worldPos), 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;
    var o: VsOut;
    o.clip = clip;
    o.uv = v.uv;
    o.tile = v.tile;
    o.palette = v.palette;
    o.flags = v.flags;
    return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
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
    let srgb = bgr555(textureLoad(uCgram, vec2<i32>(i32(palIdx & 255u), 0), 0).r);
    let albedo = srgbToLinear(srgb);
    let rim = pow(clamp(1.0 - in.uv.y, 0.0, 1.0), 2.5) * 0.14;
    let col = albedo * (ubo.ambientColor + ubo.sunColor * 0.85) + ubo.sunColor * rim;
    return vec4<f32>(col, 1.0);
}
)";

// Fullscreen tilt-shift DoF + Bloom + ACES filmic tonemap + vignette (2 sampled textures).
constexpr const char* kWorldPostWgsl = R"(
struct PostUbo {
    invW: f32,
    invH: f32,
    focalDepth: f32,
    dofStrength: f32,
    bloomStrength: f32,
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
@group(0) @binding(4) var uUiOverlay: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var o: VsOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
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

    let band = smoothstep(0.24, 0.52, abs(uv.y - 0.56));
    let px = clamp(vec2<i32>(i32(uv.x / ubo.invW), i32(uv.y / ubo.invH)),
                   vec2<i32>(0), vec2<i32>(i32(1.0 / ubo.invW) - 1, i32(1.0 / ubo.invH) - 1));
    let depth = textureLoad(uDepth, px, 0);
    let dBlur = clamp(abs(depth - ubo.focalDepth) * 6.0, 0.0, 1.0);
    let coc = clamp(max(band * 0.65, dBlur * 0.40) * ubo.dofStrength, 0.0, 1.0);

    var acc = base;
    if (coc > 0.02) {
        let r = coc * 2.0 * texel;
        acc = (base * 2.0
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>( r.x, 0.0), 0.0).rgb
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(-r.x, 0.0), 0.0).rgb
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(0.0,  r.y), 0.0).rgb
            + textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(0.0, -r.y), 0.0).rgb) / 6.0;
    }

    let br = 3.0 * texel;
    let b0 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>( br.x,  br.y), 0.0).rgb - vec3<f32>(0.75), vec3<f32>(0.0));
    let b1 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(-br.x,  br.y), 0.0).rgb - vec3<f32>(0.75), vec3<f32>(0.0));
    let b2 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>( br.x, -br.y), 0.0).rgb - vec3<f32>(0.75), vec3<f32>(0.0));
    let b3 = max(textureSampleLevel(uHdr, uSamp, uv + vec2<f32>(-br.x, -br.y), 0.0).rgb - vec3<f32>(0.75), vec3<f32>(0.0));
    let bloom = (b0 + b1 + b2 + b3) * 0.25 * ubo.bloomStrength;

    var col = acesTonemap((acc + bloom) * 1.15);
    col = pow(col, vec3<f32>(1.0 / 2.2));
    let vd = length((uv - vec2<f32>(0.5)) * vec2<f32>(1.2, 1.0));
    col *= clamp(1.0 - vd * vd * 0.24, 0.72, 1.0);
    let uiPx = clamp(vec2<i32>(i32(uv.x * 256.0), i32(uv.y * 224.0)),
                     vec2<i32>(0, 0), vec2<i32>(255, 223));
    let uiCol = textureLoad(uUiOverlay, uiPx, 0);
    if (uiCol.a > 0.01) {
        col = mix(col, uiCol.rgb, uiCol.a);
    }
    return vec4<f32>(col, 1.0);
}
)";

// Byte-exact uniform writers (avoiding C++ struct padding guesswork).
template <size_t N>
inline void putF32(std::array<uint8_t, N>& buf, size_t off, float v) {
    static_assert(N >= 4);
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

// Column-major 4x4 Gauss-Jordan matrix inverse.
bool invertMat4(const float m[16], float out[16]) {
    double a[4][8]{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            a[r][c] = static_cast<double>(m[c * 4 + r]);
        }
        a[r][4 + r] = 1.0;
    }
    for (int i = 0; i < 4; ++i) {
        int piv = i;
        double best = std::fabs(a[i][i]);
        for (int r = i + 1; r < 4; ++r) {
            const double val = std::fabs(a[r][i]);
            if (val > best) {
                best = val;
                piv = r;
            }
        }
        if (best < 1e-12) return false;
        if (piv != i) {
            for (int c = 0; c < 8; ++c) std::swap(a[i][c], a[piv][c]);
        }
        const double diag = a[i][i];
        for (int c = 0; c < 8; ++c) a[i][c] /= diag;
        for (int r = 0; r < 4; ++r) {
            if (r == i) continue;
            const double factor = a[r][i];
            for (int c = 0; c < 8; ++c) a[r][c] -= factor * a[i][c];
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[c * 4 + r] = static_cast<float>(a[r][4 + c]);
        }
    }
    return true;
}

struct WorldSpriteVertex {
    float x, y, z;
    float u, v;
    float tile;
    float palette;
    float flags;
};

static_assert(sizeof(WorldSpriteVertex) == 32);

inline void setTexEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                        wgpu::ShaderStage vis, wgpu::TextureSampleType sampleType,
                        wgpu::TextureViewDimension dim = wgpu::TextureViewDimension::e2D) {
    e.binding = binding;
    e.visibility = vis;
    e.texture.sampleType = sampleType;
    e.texture.viewDimension = dim;
}

inline void setSampEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                         wgpu::ShaderStage vis, wgpu::SamplerBindingType type) {
    e.binding = binding;
    e.visibility = vis;
    e.sampler.type = type;
}

inline void setStorageTexEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                               wgpu::ShaderStage vis, wgpu::StorageTextureAccess access,
                               wgpu::TextureFormat fmt) {
    e.binding = binding;
    e.visibility = vis;
    e.storageTexture.access = access;
    e.storageTexture.format = fmt;
    e.storageTexture.viewDimension = wgpu::TextureViewDimension::e2D;
}

inline void setBufEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                        wgpu::ShaderStage vis, wgpu::BufferBindingType type) {
    e.binding = binding;
    e.visibility = vis;
    e.buffer.type = type;
}

}  // namespace

WorldCamera WorldRenderer::buildWorldCamera(float focusX,
                                            float focusY,
                                            float focusZ,
                                            float yawRad,
                                            ff6::WorldVehicle vehicle,
                                            float altitude,
                                            uint32_t outW,
                                            uint32_t outH) {
    WorldCamera cam{};
    float dist = 185.0f;
    float height = 135.0f;
    float fov = 0.72f;
    float curv = 0.00018f;

    if (vehicle == ff6::WorldVehicle::Chocobo) {
        dist = 140.0f;
        height = 72.0f;
        fov = 0.80f;
        curv = 0.00022f;
    } else if (vehicle == ff6::WorldVehicle::Airship) {
        const float alt = std::clamp(altitude, 20.0f, 90.0f);
        dist = 185.0f + alt * 0.85f;
        height = 65.0f + alt * 1.15f;
        fov = 0.86f;
        curv = 0.00025f;
    }

    const float sinY = std::sin(yawRad);
    const float cosY = std::cos(yawRad);
    cam.eye[0] = focusX + sinY * dist;
    cam.eye[1] = focusY + height;
    cam.eye[2] = focusZ + cosY * dist;
    cam.bendCenter[0] = focusX;
    cam.bendCenter[1] = focusZ;
    cam.curvature = curv;

    const float target[3] = {focusX, focusY + 4.0f, focusZ};
    const float up[3] = {0.0f, 1.0f, 0.0f};
    cam.camFwd[0] = target[0] - cam.eye[0];
    cam.camFwd[1] = target[1] - cam.eye[1];
    cam.camFwd[2] = target[2] - cam.eye[2];
    normalize3(cam.camFwd);
    cross3(cam.camFwd, up, cam.camRight);
    normalize3(cam.camRight);

    float proj[16]{};
    makeLookAt(cam.eye, target, up, cam.view);
    const float aspect = static_cast<float>(std::max(1u, outW)) / static_cast<float>(std::max(1u, outH));
    makePerspectiveGL(fov, aspect, 12.0f, 1800.0f, proj);
    mulMat4(proj, cam.view, cam.viewProj);
    if (!invertMat4(cam.viewProj, cam.invViewProj)) {
        std::fill(cam.invViewProj, cam.invViewProj + 16, 0.0f);
        cam.invViewProj[0] = cam.invViewProj[5] = cam.invViewProj[10] = cam.invViewProj[15] = 1.0f;
    }

    const float cz = cam.viewProj[2] * focusX + cam.viewProj[6] * focusY + cam.viewProj[10] * focusZ + cam.viewProj[14];
    const float cw = cam.viewProj[3] * focusX + cam.viewProj[7] * focusY + cam.viewProj[11] * focusZ + cam.viewProj[15];
    cam.focalDepth = (cw > 1e-4f) ? (0.5f * (cz / cw) + 0.5f) : 0.85f;

    const float sunEye[3] = {focusX - 240.0f, focusY + 340.0f, focusZ + 220.0f};
    float lView[16]{};
    float lProj[16]{};
    makeLookAt(sunEye, target, up, lView);
    makeOrthoGL(-420.0f, 420.0f, -420.0f, 420.0f, 40.0f, 1200.0f, lProj);
    mulMat4(lProj, lView, cam.lightVPShadow);

    // WebGPU shadow texture UV origin is top-left while OpenGL clip Y is up: negate row 1 for fragment lookup.
    std::memcpy(cam.lightVPFrag, cam.lightVPShadow, sizeof(cam.lightVPFrag));
    cam.lightVPFrag[1]  = -cam.lightVPFrag[1];
    cam.lightVPFrag[5]  = -cam.lightVPFrag[5];
    cam.lightVPFrag[9]  = -cam.lightVPFrag[9];
    cam.lightVPFrag[13] = -cam.lightVPFrag[13];
    return cam;
}

bool WorldRenderer::init(const wgpu::Device& device,
                         const WorldShaderSources& shaders,
                         uint32_t renderW,
                         uint32_t renderH,
                         wgpu::TextureFormat targetFormat) {
    ready_ = false;
    renderW_ = std::max(1u, renderW);
    renderH_ = std::max(1u, renderH);

    // 1. Initialize Phase 3 compute-LOD terrain system.
    terrainLod_.init(device, 256u);

    // 2. Allocate LUT/material, heightfield, dummy, and render target textures.
    lutTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 256u, .height = 8u, .format = gfx_wgpu::GlFormat::R16UI,
                                      .sampled = true, .copySrc = false, .copyDst = true, .label = "world_lut"});
    matTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 256u, .height = 256u, .format = gfx_wgpu::GlFormat::R16UI,
                                      .sampled = true, .copySrc = false, .copyDst = true, .label = "world_mat"});

    auto makeHf = [&](const char* label) {
        return gfx_wgpu::Texture::create(
            device, gfx_wgpu::TextureDesc{.width = kHfRes, .height = kHfRes, .format = gfx_wgpu::GlFormat::RGBA16F,
                                          .storage = true, .sampled = true, .copySrc = true, .copyDst = true,
                                          .label = label});
    };
    hfClass_  = makeHf("world_hf_class");
    hfTmp_    = makeHf("world_hf_tmp");
    hfSmall_  = makeHf("world_hf_small");
    hfLarge_  = makeHf("world_hf_large");
    hfHeight_ = makeHf("world_hf_height");

    dummyHf_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 1u, .height = 1u, .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .sampled = true, .copySrc = false, .copyDst = true, .label = "world_dummy_hf"});
    dummyRgba8_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 1u, .height = 1u, .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true, .label = "world_dummy_rgba8"});
    aaArtDummy_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 1u, .height = 1u, .depthOrLayers = 2u,
                                      .dimension = wgpu::TextureDimension::e2D,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true, .label = "world_aa_art_dummy"});
    {
        wgpu::TextureViewDescriptor tvd{};
        tvd.format = wgpu::TextureFormat::RGBA8Unorm;
        tvd.dimension = wgpu::TextureViewDimension::e2DArray;
        tvd.baseMipLevel = 0;
        tvd.mipLevelCount = 1;
        tvd.baseArrayLayer = 0;
        tvd.arrayLayerCount = 2;
        aaArtDummyView_ = aaArtDummy_.handle().CreateView(&tvd);
    }

    {
        wgpu::Queue q = device.GetQueue();
        const uint16_t zeroHf[4] = {0, 0, 0, 0};
        dummyHf_.upload2D(q, zeroHf, 8u, 0, 0);
        const uint8_t zeroRgba[4] = {0, 0, 0, 255};
        dummyRgba8_.upload2D(q, zeroRgba, 4u, 0, 0);
        aaArtDummy_.upload2D(q, zeroRgba, 4u, 0, 0);
        aaArtDummy_.upload2D(q, zeroRgba, 4u, 0, 1);
    }

    shadowDepth_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = kShadowSize, .height = kShadowSize,
                                      .format = gfx_wgpu::GlFormat::DEPTH32F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "world_shadow_depth"});
    hdrColor_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "world_hdr_color"});
    normalBuf_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "world_normal_buf"});
    sceneDepth_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::DEPTH32F,
                                      .renderAttachment = true, .sampled = true, .copySrc = false, .copyDst = false,
                                      .label = "world_scene_depth"});

    // 3. Samplers
    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::Repeat;
        sd.addressModeV = wgpu::AddressMode::Repeat;
        heightRepeatSampler_ = device.CreateSampler(&sd);
    }
    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        linearClampSampler_ = device.CreateSampler(&sd);
    }
    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.compare = wgpu::CompareFunction::LessEqual;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        shadowCmpSampler_ = device.CreateSampler(&sd);
    }

    // 4. Uniform & storage buffers
    hfClassifyUbo_  = gfx_wgpu::Buffer::create(device, {64u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_hf_classify_ubo"});
    hfBlurUbo_      = gfx_wgpu::Buffer::create(device, {4u * kBlurUboStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_hf_blur_ubo"});
    hfCombineUbo_   = gfx_wgpu::Buffer::create(device, {128u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_hf_combine_ubo"});
    skyUbo_         = gfx_wgpu::Buffer::create(device, {512u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_sky_ubo"});
    terrainFragUbo_ = gfx_wgpu::Buffer::create(device, {448u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_terrain_frag_ubo"});
    blobStorageBuf_ = gfx_wgpu::Buffer::create(device, {kMaxBlobs * 32u, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst, "world_blobs_ssbo"});
    blobVertUbo_    = gfx_wgpu::Buffer::create(device, {96u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_blob_vert_ubo"});
    blobFragUbo_    = gfx_wgpu::Buffer::create(device, {16u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_blob_frag_ubo"});
    spriteUbo_      = gfx_wgpu::Buffer::create(device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_sprite_ubo"});
    postUbo_        = gfx_wgpu::Buffer::create(device, {64u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "world_post_ubo"});

    // 5. Compile all shaders.
    wgpu::ShaderModule hfClassMod   = compileWgsl(device, shaders.hfClassifyComp, "world_hf_classify");
    wgpu::ShaderModule hfBlurMod    = compileWgsl(device, shaders.hfBlurComp, "world_hf_blur");
    wgpu::ShaderModule hfCombineMod = compileWgsl(device, shaders.hfCombineComp, "world_hf_combine");
    wgpu::ShaderModule fsVertMod    = compileWgsl(device, shaders.fullscreenVert, "common_fullscreen_vert");
    wgpu::ShaderModule skyFragMod   = compileWgsl(device, shaders.skyFrag, "world_sky_frag");
    wgpu::ShaderModule depthFragMod = compileWgsl(device, shaders.depthFrag, "world_depth_frag");
    wgpu::ShaderModule terrFragMod  = compileWgsl(device, shaders.terrainFrag, "world_terrain_frag");
    wgpu::ShaderModule blobVertMod  = compileWgsl(device, shaders.blobVert, "world_blob_vert");
    wgpu::ShaderModule blobFragMod  = compileWgsl(device, shaders.blobFrag, "world_blob_frag");
    wgpu::ShaderModule spriteMod    = compileWgsl(device, kWorldSpriteWgsl, "world_sprite_wgsl");
    postMod_                        = compileWgsl(device, kWorldPostWgsl, "world_post_wgsl");

    if (!hfClassMod || !hfBlurMod || !hfCombineMod || !fsVertMod || !skyFragMod ||
        !depthFragMod || !terrFragMod || !blobVertMod || !blobFragMod || !spriteMod || !postMod_) {
        std::fprintf(stderr, "[world_renderer] Missing required WGSL shader module\n");
        return false;
    }

    // 6. Heightfield Classify compute pipeline (@group(0) bindings 0..9)
    {
        std::array<wgpu::BindGroupLayoutEntry, 10> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[3], 3, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[4], 4, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[5], 5, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Float);
        setSampEntry(e[6], 6, wgpu::ShaderStage::Compute, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[7], 7, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setStorageTexEntry(e[8], 8, wgpu::ShaderStage::Compute, wgpu::StorageTextureAccess::WriteOnly, wgpu::TextureFormat::RGBA16Float);
        setBufEntry(e[9], 9, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Uniform);

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        hfClassifyBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &hfClassifyBgl_;
        wgpu::ComputePipelineDescriptor cpd{};
        cpd.layout = device.CreatePipelineLayout(&pld);
        cpd.compute.module = hfClassMod;
        cpd.compute.entryPoint = "main";
        hfClassifyPipe_ = device.CreateComputePipeline(&cpd);
    }

    // 7. Heightfield Blur compute pipeline (@group(0) bindings 0..2)
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> e{};
        setStorageTexEntry(e[0], 0, wgpu::ShaderStage::Compute, wgpu::StorageTextureAccess::ReadOnly, wgpu::TextureFormat::RGBA16Float);
        setStorageTexEntry(e[1], 1, wgpu::ShaderStage::Compute, wgpu::StorageTextureAccess::WriteOnly, wgpu::TextureFormat::RGBA16Float);
        setBufEntry(e[2], 2, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Uniform);

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        hfBlurBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &hfBlurBgl_;
        wgpu::ComputePipelineDescriptor cpd{};
        cpd.layout = device.CreatePipelineLayout(&pld);
        cpd.compute.module = hfBlurMod;
        cpd.compute.entryPoint = "main";
        hfBlurPipe_ = device.CreateComputePipeline(&cpd);
    }

    // 8. Heightfield Combine compute pipeline (@group(0) bindings 0..12)
    {
        std::array<wgpu::BindGroupLayoutEntry, 13> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[3], 3, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[4], 4, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setTexEntry(e[5], 5, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Float);
        setSampEntry(e[6], 6, wgpu::ShaderStage::Compute, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[7], 7, wgpu::ShaderStage::Compute, wgpu::TextureSampleType::Uint);
        setStorageTexEntry(e[8], 8, wgpu::ShaderStage::Compute, wgpu::StorageTextureAccess::ReadOnly, wgpu::TextureFormat::RGBA16Float);
        setStorageTexEntry(e[9], 9, wgpu::ShaderStage::Compute, wgpu::StorageTextureAccess::ReadOnly, wgpu::TextureFormat::RGBA16Float);
        setStorageTexEntry(e[10], 10, wgpu::ShaderStage::Compute, wgpu::StorageTextureAccess::ReadOnly, wgpu::TextureFormat::RGBA16Float);
        setStorageTexEntry(e[11], 11, wgpu::ShaderStage::Compute, wgpu::StorageTextureAccess::WriteOnly, wgpu::TextureFormat::RGBA16Float);
        setBufEntry(e[12], 12, wgpu::ShaderStage::Compute, wgpu::BufferBindingType::Uniform);

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        hfCombineBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &hfCombineBgl_;
        wgpu::ComputePipelineDescriptor cpd{};
        cpd.layout = device.CreatePipelineLayout(&pld);
        cpd.compute.module = hfCombineMod;
        cpd.compute.entryPoint = "main";
        hfCombinePipe_ = device.CreateComputePipeline(&cpd);
    }

    // 9. Sky dome pipeline (common_fullscreen.vert + world_sky.frag; @group(1) bindings 0..10)
    // Note: world_sky.frag.wgsl declares bindings 8/9 as texture_2d<f32> + filtering sampler.
    {
        wgpu::BindGroupLayoutDescriptor emptyBgld{};
        emptyBgld.entryCount = 0;
        wgpu::BindGroupLayout emptyBgl = device.CreateBindGroupLayout(&emptyBgld);
        wgpu::BindGroupDescriptor emptyBgd{};
        emptyBgd.layout = emptyBgl;
        emptyBgd.entryCount = 0;
        emptyBg_ = device.CreateBindGroup(&emptyBgd);

        std::array<wgpu::BindGroupLayoutEntry, 11> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[5], 5, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[6], 6, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[7], 7, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[8], 8, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[9], 9, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[10], 10, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        skyBgl_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl, skyBgl_};
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = bgls.size();
        pld.bindGroupLayouts = bgls.data();

        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;

        wgpu::FragmentState fs{};
        fs.module = skyFragMod;
        fs.entryPoint = "main";
        fs.targetCount = targets.size();
        fs.targets = targets.data();

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::False;
        ds.depthCompare = wgpu::CompareFunction::Always;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod;
        rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        skyPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 10. Shadow pass pipeline (terrain_lod.vert + world_depth.frag)
    {
        wgpu::BindGroupLayout drawBgl = terrainLod_.drawBindGroupLayout();
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &drawBgl;

        wgpu::FragmentState fs{};
        fs.module = depthFragMod;
        fs.entryPoint = "main";
        fs.targetCount = 0;

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;
        ds.depthBias = 2;
        ds.depthBiasSlopeScale = 1.5f;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = terrainLod_.vertexShaderModule();
        rpd.vertex.entryPoint = "vs_main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        shadowPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 11. Curved Terrain MRT pipeline (terrain_lod.vert @group(0) + world_terrain.frag @group(1))
    {
        std::array<wgpu::BindGroupLayoutEntry, 15> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[5], 5, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[6], 6, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[7], 7, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[8], 8, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[9], 9, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[10], 10, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Depth);
        setSampEntry(e[11], 11, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Comparison);
        setTexEntry(e[12], 12, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float, wgpu::TextureViewDimension::e2DArray);
        setSampEntry(e[13], 13, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[14], 14, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        terrainFragBgl_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupLayout, 2> bgls = {terrainLod_.drawBindGroupLayout(), terrainFragBgl_};
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = bgls.size();
        pld.bindGroupLayouts = bgls.data();

        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;

        wgpu::FragmentState fs{};
        fs.module = terrFragMod;
        fs.entryPoint = "main";
        fs.targetCount = targets.size();
        fs.targets = targets.data();

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = terrainLod_.vertexShaderModule();
        rpd.vertex.entryPoint = "vs_main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        terrainPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 12. Ground-conforming contact blob pipeline (world_blob.vert @group(0) + world_blob.frag @group(1))
    {
        std::array<wgpu::BindGroupLayoutEntry, 10> e0{};
        setBufEntry(e0[0], 0, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::ReadOnlyStorage);
        setTexEntry(e0[1], 1, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Uint);
        setTexEntry(e0[2], 2, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Uint);
        setTexEntry(e0[3], 3, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Uint);
        setTexEntry(e0[4], 4, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Uint);
        setTexEntry(e0[5], 5, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Uint);
        setTexEntry(e0[6], 6, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Float);
        setSampEntry(e0[7], 7, wgpu::ShaderStage::Vertex, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e0[8], 8, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Uint);
        setBufEntry(e0[9], 9, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::Uniform);

        wgpu::BindGroupLayoutDescriptor b0{};
        b0.entryCount = e0.size();
        b0.entries = e0.data();
        blobBgl0_ = device.CreateBindGroupLayout(&b0);

        wgpu::BindGroupLayoutEntry e1{};
        setBufEntry(e1, 0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor b1{};
        b1.entryCount = 1;
        b1.entries = &e1;
        blobBgl1_ = device.CreateBindGroupLayout(&b1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {blobBgl0_, blobBgl1_};
        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = bgls.size();
        pld.bindGroupLayouts = bgls.data();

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
        fs.module = blobFragMod;
        fs.entryPoint = "main";
        fs.targetCount = 1;
        fs.targets = &target;

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::False;
        ds.depthCompare = wgpu::CompareFunction::LessEqual;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = blobVertMod;
        rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        blobPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 13. 3D OAM sprite billboard pipeline
    {
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        setBufEntry(e[0], 0, wgpu::ShaderStage::Vertex | wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Uint);
        setTexEntry(e[3], 3, wgpu::ShaderStage::Vertex, wgpu::TextureSampleType::Float);
        setSampEntry(e[4], 4, wgpu::ShaderStage::Vertex, wgpu::SamplerBindingType::Filtering);

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        spriteBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &spriteBgl_;

        std::array<wgpu::VertexAttribute, 5> attrs{};
        attrs[0].format = wgpu::VertexFormat::Float32x3; attrs[0].offset = 0;  attrs[0].shaderLocation = 0;
        attrs[1].format = wgpu::VertexFormat::Float32x2; attrs[1].offset = 12; attrs[1].shaderLocation = 1;
        attrs[2].format = wgpu::VertexFormat::Float32;   attrs[2].offset = 20; attrs[2].shaderLocation = 2;
        attrs[3].format = wgpu::VertexFormat::Float32;   attrs[3].offset = 24; attrs[3].shaderLocation = 3;
        attrs[4].format = wgpu::VertexFormat::Float32;   attrs[4].offset = 28; attrs[4].shaderLocation = 4;

        wgpu::VertexBufferLayout vbl{};
        vbl.arrayStride = sizeof(WorldSpriteVertex);
        vbl.attributeCount = attrs.size();
        vbl.attributes = attrs.data();

        wgpu::ColorTargetState target{};
        target.format = wgpu::TextureFormat::RGBA16Float;

        wgpu::FragmentState fs{};
        fs.module = spriteMod;
        fs.entryPoint = "fs_main";
        fs.targetCount = 1;
        fs.targets = &target;

        wgpu::DepthStencilState ds{};
        ds.format = wgpu::TextureFormat::Depth32Float;
        ds.depthWriteEnabled = wgpu::OptionalBool::True;
        ds.depthCompare = wgpu::CompareFunction::Less;

        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = spriteMod;
        rpd.vertex.entryPoint = "vs_main";
        rpd.vertex.bufferCount = 1;
        rpd.vertex.buffers = &vbl;
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        rpd.depthStencil = &ds;
        spritePipe_ = device.CreateRenderPipeline(&rpd);
    }

    // 14. Post-process BGL & pipeline (with uUiOverlay)
    {
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        setBufEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        setTexEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Depth);
        setSampEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);

        wgpu::BindGroupLayoutDescriptor bgld{};
        bgld.entryCount = e.size();
        bgld.entries = e.data();
        postBgl_ = device.CreateBindGroupLayout(&bgld);

        wgpu::PipelineLayoutDescriptor pld{};
        pld.bindGroupLayoutCount = 1;
        pld.bindGroupLayouts = &postBgl_;
        postLayout_ = device.CreatePipelineLayout(&pld);
    }
    wgpu::RenderPipeline p = getOrCreatePostPipeline(device, targetFormat);
    (void)p;

    // Pre-create static bind group (blob1). postBg_ is built lazily with uUiOverlay.
    {
        wgpu::BindGroupEntry be1{};
        be1.binding = 0; be1.buffer = blobFragUbo_.handle(); be1.size = 16u;
        wgpu::BindGroupDescriptor bd1{}; bd1.layout = blobBgl1_; bd1.entryCount = 1; bd1.entries = &be1;
        blobBg1_ = device.CreateBindGroup(&bd1);
        ++bgCreateCount_;
    }

    ready_ = (hfClassifyPipe_ && hfBlurPipe_ && hfCombinePipe_ && skyPipe_ &&
              shadowPipe_ && terrainPipe_ && blobPipe_ && spritePipe_ && !postPipes_.empty());
    return ready_;
}

wgpu::RenderPipeline WorldRenderer::getOrCreatePostPipeline(const wgpu::Device& device,
                                                            wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = postPipes_.find(key);
    if (it != postPipes_.end()) return it->second;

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

void WorldRenderer::rebuildHeightfield(const wgpu::Device& device,
                                       const wgpu::Queue& queue,
                                       const wgpu::CommandEncoder& encoder,
                                       const SnesGpuState& snesGpu,
                                       const ff6::WorldLutData& lutData) {
    if (!ready_) return;
    lutTex_.upload2D(queue, lutData.lut.data(), 2u, 0, 0);
    matTex_.upload2D(queue, lutData.mat.data(), 2u, 0, 0);

    const uint32_t wg = (kHfRes + 15u) / 16u;

    // 1. hf_classify: 256x256 -> hfClass_
    {
        std::array<uint8_t, 32> u{};
        putVec2(u, 0, 2048.0f, 2048.0f);
        putF32(u, 8, 0.00020f);
        putI32(u, 12, static_cast<int32_t>(kHfRes));
        hfClassifyUbo_.upload(queue, u.data(), u.size());

        std::array<wgpu::BindGroupEntry, 10> be{};
        be[0].binding = 0; be[0].textureView = snesGpu.snesMemory().defaultView();
        be[1].binding = 1; be[1].textureView = snesGpu.cgram().defaultView();
        be[2].binding = 2; be[2].textureView = snesGpu.oam().defaultView();
        be[3].binding = 3; be[3].textureView = snesGpu.oamHi().defaultView();
        be[4].binding = 4; be[4].textureView = lutTex_.defaultView();
        be[5].binding = 5; be[5].textureView = dummyHf_.defaultView();
        be[6].binding = 6; be[6].sampler = heightRepeatSampler_;
        be[7].binding = 7; be[7].textureView = matTex_.defaultView();
        be[8].binding = 8; be[8].textureView = hfClass_.defaultView();
        be[9].binding = 9; be[9].buffer = hfClassifyUbo_.handle(); be[9].size = 32u;

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = hfClassifyBgl_;
        bgd.entryCount = be.size();
        bgd.entries = be.data();
        wgpu::BindGroup bg = device.CreateBindGroup(&bgd);

        auto cpass = encoder.BeginComputePass();
        cpass.SetPipeline(hfClassifyPipe_);
        cpass.SetBindGroup(0, bg);
        cpass.DispatchWorkgroups(wg, wg, 1);
        cpass.End();
    }

    // 2. 4x hf_blur: small (sigma=1.5) & large (sigma=4.5) using 4 aligned UBO slices
    auto dispatchBlur = [&](uint32_t slice, const wgpu::TextureView& inView,
                            const wgpu::TextureView& outView, int32_t dx, int32_t dy, float sigma) {
        std::array<uint8_t, 32> u{};
        putI32(u, 0, static_cast<int32_t>(kHfRes));
        putI32(u, 8, dx);
        putI32(u, 12, dy);
        putF32(u, 16, sigma);
        const uint64_t off = static_cast<uint64_t>(slice) * kBlurUboStride;
        hfBlurUbo_.upload(queue, u.data(), u.size(), off);

        std::array<wgpu::BindGroupEntry, 3> be{};
        be[0].binding = 0; be[0].textureView = inView;
        be[1].binding = 1; be[1].textureView = outView;
        be[2].binding = 2; be[2].buffer = hfBlurUbo_.handle(); be[2].offset = off; be[2].size = 32u;

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = hfBlurBgl_;
        bgd.entryCount = be.size();
        bgd.entries = be.data();
        wgpu::BindGroup bg = device.CreateBindGroup(&bgd);

        auto cpass = encoder.BeginComputePass();
        cpass.SetPipeline(hfBlurPipe_);
        cpass.SetBindGroup(0, bg);
        cpass.DispatchWorkgroups(wg, wg, 1);
        cpass.End();
    };
    dispatchBlur(0u, hfClass_.defaultView(), hfTmp_.defaultView(),   1, 0, 1.5f);
    dispatchBlur(1u, hfTmp_.defaultView(),   hfSmall_.defaultView(), 0, 1, 1.5f);
    dispatchBlur(2u, hfSmall_.defaultView(), hfTmp_.defaultView(),   1, 0, 4.5f);
    dispatchBlur(3u, hfTmp_.defaultView(),   hfLarge_.defaultView(), 0, 1, 4.5f);

    // 3. hf_combine: hfClass + hfSmall + hfLarge -> hfHeight_
    {
        std::array<uint8_t, 112> u{};
        putVec2(u, 0, 2048.0f, 2048.0f); // uBendCenter
        putF32(u, 8, 0.00020f);          // uCurvature
        putI32(u, 12, 0);                // uCollapseRelief
        putI32(u, 16, 0);                // uRidges
        putI32(u, 20, 0);                // uRubble
        putI32(u, 24, 0);                // uFalls
        putI32(u, 28, 0);                // uBridges
        putF32(u, 32, 0.0f);             // uCollapsePlateau
        putI32(u, 36, static_cast<int32_t>(kHfRes)); // uRes
        putF32(u, 40, 5.0f);             // uDuneH
        putF32(u, 44, 3.5f);             // uHillH
        putF32(u, 48, 1.8f);             // uPeakSharp
        putF32(u, 52, 1.0f);             // uMountainArt
        putF32(u, 56, 1.0f);             // uMountainPeakScale
        putF32(u, 60, 1.5f);             // uLandH
        putF32(u, 64, 4.0f);             // uSeaDepth
        putF32(u, 68, 26.0f);            // uMtnH
        putF32(u, 72, 36.0f);            // uMtnMass
        putF32(u, 76, 8.0f);             // uMtnDetail
        putF32(u, 80, 16.0f);            // uMtnPeaks
        putF32(u, 84, 10.0f);            // uCanopyH
        putF32(u, 88, 3.0f);             // uCanopyDetail
        putF32(u, 92, 0.45f);            // uCanopyRound
        putF32(u, 96, 0.30f);            // uCanopyEdge
        hfCombineUbo_.upload(queue, u.data(), u.size());

        std::array<wgpu::BindGroupEntry, 13> be{};
        be[0].binding = 0; be[0].textureView = snesGpu.snesMemory().defaultView();
        be[1].binding = 1; be[1].textureView = snesGpu.cgram().defaultView();
        be[2].binding = 2; be[2].textureView = snesGpu.oam().defaultView();
        be[3].binding = 3; be[3].textureView = snesGpu.oamHi().defaultView();
        be[4].binding = 4; be[4].textureView = lutTex_.defaultView();
        be[5].binding = 5; be[5].textureView = dummyHf_.defaultView();
        be[6].binding = 6; be[6].sampler = heightRepeatSampler_;
        be[7].binding = 7; be[7].textureView = matTex_.defaultView();
        be[8].binding = 8; be[8].textureView = hfClass_.defaultView();
        be[9].binding = 9; be[9].textureView = hfSmall_.defaultView();
        be[10].binding = 10; be[10].textureView = hfLarge_.defaultView();
        be[11].binding = 11; be[11].textureView = hfHeight_.defaultView();
        be[12].binding = 12; be[12].buffer = hfCombineUbo_.handle(); be[12].size = 112u;

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = hfCombineBgl_;
        bgd.entryCount = be.size();
        bgd.entries = be.data();
        wgpu::BindGroup bg = device.CreateBindGroup(&bgd);

        auto cpass = encoder.BeginComputePass();
        cpass.SetPipeline(hfCombinePipe_);
        cpass.SetBindGroup(0, bg);
        cpass.DispatchWorkgroups(wg, wg, 1);
        cpass.End();
    }
}

void WorldRenderer::render(const wgpu::Device& device,
                           const wgpu::Queue& queue,
                           const wgpu::CommandEncoder& encoder,
                           const SnesGpuState& snesGpu,
                           const WorldRenderParams& params,
                           const wgpu::TextureView& targetView,
                           wgpu::TextureFormat targetFormat,
                           uint32_t outW,
                           uint32_t outH) {
    if (!ready_) return;
    (void)outW;
    (void)outH;

    const auto& cam = params.camera;

    // Shared lighting / atmosphere constants (World of Balance vs World of Ruin)
    float toLight[3] = {-0.46f, 0.72f, 0.52f};
    normalize3(toLight);
    const float sunColor[3]   = {params.ruinWorld ? 1.25f : 1.35f, params.ruinWorld ? 0.72f : 1.18f, params.ruinWorld ? 0.45f : 0.94f};
    const float ambient[3]    = {params.ruinWorld ? 0.24f : 0.28f, params.ruinWorld ? 0.19f : 0.36f, params.ruinWorld ? 0.28f : 0.50f};
    const float bounce[3]     = {params.ruinWorld ? 0.16f : 0.18f, params.ruinWorld ? 0.12f : 0.22f, params.ruinWorld ? 0.15f : 0.16f};
    const float fogColor[3]   = {params.ruinWorld ? 0.26f : 0.32f, params.ruinWorld ? 0.18f : 0.50f, params.ruinWorld ? 0.30f : 0.78f};
    const float fogFar[3]     = {params.ruinWorld ? 0.36f : 0.50f, params.ruinWorld ? 0.20f : 0.70f, params.ruinWorld ? 0.32f : 0.94f};
    const float skyZenith[3]  = {params.ruinWorld ? 0.11f : 0.06f, params.ruinWorld ? 0.08f : 0.20f, params.ruinWorld ? 0.22f : 0.68f};
    const float skyHorizon[3] = {params.ruinWorld ? 0.52f : 0.40f, params.ruinWorld ? 0.24f : 0.64f, params.ruinWorld ? 0.32f : 0.92f};
    const float cloudCol[3]   = {params.ruinWorld ? 0.50f : 0.98f, params.ruinWorld ? 0.34f : 0.98f, params.ruinWorld ? 0.46f : 1.00f};

    // Pass 1: TerrainLodPipeline compute frustum cull + 7-tier LOD selection
    const float windowHalf = 0.5f * params.patchSize * static_cast<float>(params.patchCount);
    terrainLod_.resetDrawArgs(queue);
    {
        gfx_wgpu::TerrainCullParams cp{};
        std::memcpy(cp.cullVP, cam.viewProj, sizeof(cp.cullVP));
        std::memcpy(cp.camPos, cam.eye, sizeof(cp.camPos));
        cp.lodScale = params.lodScale;
        cp.patchOrigin[0] = cam.bendCenter[0] - windowHalf;
        cp.patchOrigin[1] = cam.bendCenter[1] - windowHalf;
        cp.patchSize = params.patchSize;
        cp.patchCount = params.patchCount;
        cp.minH = -16.0f;
        cp.maxH = 128.0f;
        cp.bendCenter[0] = cam.bendCenter[0];
        cp.bendCenter[1] = cam.bendCenter[1];
        cp.curvature = cam.curvature;
        cp.worldPx = kWorldPx;
        cp.stageEnabled = 0u;
        terrainLod_.dispatchCull(device, queue, encoder, cp, hfHeight_.defaultView(), heightRepeatSampler_);
    }

    // Pass 2: 1024x1024 Depth32Float shadow map (terrain_lod.vert + world_depth.frag)
    {
        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = shadowDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = 0;
        rpd.depthStencilAttachment = &da;

        gfx_wgpu::TerrainDrawParams dp{};
        std::memcpy(dp.viewProj, cam.lightVPShadow, sizeof(dp.viewProj));
        dp.bendCenter[0] = cam.bendCenter[0];
        dp.bendCenter[1] = cam.bendCenter[1];
        dp.curvature = 0.0f; // Match lighting.glsl shadow lookup (unbent world space)
        dp.worldPx = kWorldPx;

        auto pass = encoder.BeginRenderPass(&rpd);
        for (uint32_t t = 0; t < gfx_wgpu::TerrainLodPipeline::kTierCount; ++t) {
            terrainLod_.drawTier(device, queue, pass, t, dp, hfHeight_.defaultView(), heightRepeatSampler_, shadowPipe_);
        }
        pass.End();
    }

    // Upload Sky UBO (512 B)
    {
        std::array<uint8_t, 512> u{};
        putVec2(u, 0, cam.bendCenter[0], cam.bendCenter[1]);
        putF32(u, 8, cam.curvature);
        putMat4(u, 16, cam.lightVPFrag);
        putVec3(u, 80, toLight[0], toLight[1], toLight[2]);
        putVec3(u, 96, sunColor[0], sunColor[1], sunColor[2]);
        putVec3(u, 112, ambient[0], ambient[1], ambient[2]);
        putVec3(u, 128, bounce[0], bounce[1], bounce[2]);
        putVec3(u, 144, cam.eye[0], cam.eye[1], cam.eye[2]);
        putVec3(u, 160, fogColor[0], fogColor[1], fogColor[2]);
        putF32(u, 172, 0.0018f);
        putF32(u, 176, 180.0f);
        putF32(u, 180, 0.85f);
        putF32(u, 184, 1.0f / static_cast<float>(kShadowSize));
        putF32(u, 188, params.time);
        putF32(u, 192, params.cloudShadow);
        putF32(u, 196, 1.0f / 160.0f);
        putVec2(u, 200, 0.04f, 0.015f);
        putVec3(u, 208, skyZenith[0], skyZenith[1], skyZenith[2]);
        putVec3(u, 224, skyHorizon[0], skyHorizon[1], skyHorizon[2]);
        putVec3(u, 240, fogFar[0], fogFar[1], fogFar[2]);
        putVec2(u, 256, 260.0f, 700.0f);
        putMat4(u, 272, cam.invViewProj);
        putI32(u, 336, 0);    // uUseBg2
        putF32(u, 364, 1.0f); // uSkyExposure
        putVec3(u, 368, cloudCol[0], cloudCol[1], cloudCol[2]);
        putF32(u, 380, params.skyClouds);
        putF32(u, 384, 0.06f); // uHorizonDip
        putI32(u, 388, 0);     // uCloudLayers
        putI32(u, 392, params.ruinWorld ? 1 : 0);
        putI32(u, 396, 0);     // uApproach
        skyUbo_.upload(queue, u.data(), u.size());
    }

    // Pass 3: Sky dome MRT (clears hdrColor_, normalBuf_, sceneDepth_)
    {
        std::array<wgpu::RenderPassColorAttachment, 2> cas{};
        cas[0].view = hdrColor_.defaultView();
        cas[0].loadOp = wgpu::LoadOp::Clear;
        cas[0].storeOp = wgpu::StoreOp::Store;
        cas[0].clearValue = {fogColor[0], fogColor[1], fogColor[2], 1.0};
        cas[1].view = normalBuf_.defaultView();
        cas[1].loadOp = wgpu::LoadOp::Clear;
        cas[1].storeOp = wgpu::StoreOp::Store;
        cas[1].clearValue = {0.5, 0.5, 1.0, 0.95};

        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = cas.size();
        rpd.colorAttachments = cas.data();
        rpd.depthStencilAttachment = &da;

        const WGPUTexture snesKey = snesGpu.snesMemory().handle().Get();
        if (!skyBg_ || !terrainFragBg_ || !blobBg0_ || !spriteBg_ || !postBg_ || cachedSnesKey_ != snesKey) {
            {
                std::array<wgpu::BindGroupEntry, 11> be{};
                be[0].binding = 0; be[0].textureView = snesGpu.snesMemory().defaultView();
                be[1].binding = 1; be[1].textureView = snesGpu.cgram().defaultView();
                be[2].binding = 2; be[2].textureView = snesGpu.oam().defaultView();
                be[3].binding = 3; be[3].textureView = snesGpu.oamHi().defaultView();
                be[4].binding = 4; be[4].textureView = lutTex_.defaultView();
                be[5].binding = 5; be[5].textureView = hfHeight_.defaultView();
                be[6].binding = 6; be[6].sampler = heightRepeatSampler_;
                be[7].binding = 7; be[7].textureView = matTex_.defaultView();
                be[8].binding = 8; be[8].textureView = dummyRgba8_.defaultView();
                be[9].binding = 9; be[9].sampler = linearClampSampler_;
                be[10].binding = 10; be[10].buffer = skyUbo_.handle(); be[10].size = 512u;
                wgpu::BindGroupDescriptor bgd{}; bgd.layout = skyBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
                skyBg_ = device.CreateBindGroup(&bgd);
                ++bgCreateCount_;
            }
            {
                std::array<wgpu::BindGroupEntry, 15> be{};
                be[0].binding = 0; be[0].textureView = snesGpu.snesMemory().defaultView();
                be[1].binding = 1; be[1].textureView = snesGpu.cgram().defaultView();
                be[2].binding = 2; be[2].textureView = snesGpu.oam().defaultView();
                be[3].binding = 3; be[3].textureView = snesGpu.oamHi().defaultView();
                be[4].binding = 4; be[4].textureView = lutTex_.defaultView();
                be[5].binding = 5; be[5].textureView = hfHeight_.defaultView();
                be[6].binding = 6; be[6].sampler = heightRepeatSampler_;
                be[7].binding = 7; be[7].textureView = matTex_.defaultView();
                be[8].binding = 8; be[8].textureView = dummyRgba8_.defaultView();
                be[9].binding = 9; be[9].sampler = linearClampSampler_;
                be[10].binding = 10; be[10].textureView = shadowDepth_.defaultView();
                be[11].binding = 11; be[11].sampler = shadowCmpSampler_;
                be[12].binding = 12; be[12].textureView = aaArtDummyView_;
                be[13].binding = 13; be[13].sampler = linearClampSampler_;
                be[14].binding = 14; be[14].buffer = terrainFragUbo_.handle(); be[14].size = 448u;
                wgpu::BindGroupDescriptor bgd{}; bgd.layout = terrainFragBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
                terrainFragBg_ = device.CreateBindGroup(&bgd);
                ++bgCreateCount_;
            }
            {
                std::array<wgpu::BindGroupEntry, 10> be0{};
                be0[0].binding = 0; be0[0].buffer = blobStorageBuf_.handle(); be0[0].size = blobStorageBuf_.size();
                be0[1].binding = 1; be0[1].textureView = snesGpu.snesMemory().defaultView();
                be0[2].binding = 2; be0[2].textureView = snesGpu.cgram().defaultView();
                be0[3].binding = 3; be0[3].textureView = snesGpu.oam().defaultView();
                be0[4].binding = 4; be0[4].textureView = snesGpu.oamHi().defaultView();
                be0[5].binding = 5; be0[5].textureView = lutTex_.defaultView();
                be0[6].binding = 6; be0[6].textureView = hfHeight_.defaultView();
                be0[7].binding = 7; be0[7].sampler = heightRepeatSampler_;
                be0[8].binding = 8; be0[8].textureView = matTex_.defaultView();
                be0[9].binding = 9; be0[9].buffer = blobVertUbo_.handle(); be0[9].size = 96u;
                wgpu::BindGroupDescriptor bd0{}; bd0.layout = blobBgl0_; bd0.entryCount = be0.size(); bd0.entries = be0.data();
                blobBg0_ = device.CreateBindGroup(&bd0);
                ++bgCreateCount_;
            }
            {
                std::array<wgpu::BindGroupEntry, 5> be{};
                be[0].binding = 0; be[0].buffer = spriteUbo_.handle(); be[0].size = 128u;
                be[1].binding = 1; be[1].textureView = snesGpu.snesMemory().defaultView();
                be[2].binding = 2; be[2].textureView = snesGpu.cgram().defaultView();
                be[3].binding = 3; be[3].textureView = hfHeight_.defaultView();
                be[4].binding = 4; be[4].sampler = heightRepeatSampler_;
                wgpu::BindGroupDescriptor bgd{}; bgd.layout = spriteBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
                spriteBg_ = device.CreateBindGroup(&bgd);
                ++bgCreateCount_;
            }
            {
                std::array<wgpu::BindGroupEntry, 5> be{};
                be[0].binding = 0; be[0].buffer = postUbo_.handle(); be[0].size = 32u;
                be[1].binding = 1; be[1].textureView = hdrColor_.defaultView();
                be[2].binding = 2; be[2].textureView = sceneDepth_.defaultView();
                be[3].binding = 3; be[3].sampler = linearClampSampler_;
                be[4].binding = 4; be[4].textureView = snesGpu.uiOverlay().defaultView();
                wgpu::BindGroupDescriptor bgd{}; bgd.layout = postBgl_; bgd.entryCount = be.size(); bgd.entries = be.data();
                postBg_ = device.CreateBindGroup(&bgd);
                ++bgCreateCount_;
            }
            cachedSnesKey_ = snesKey;
        }

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(skyPipe_);
        pass.SetBindGroup(0, emptyBg_);
        pass.SetBindGroup(1, skyBg_);
        pass.Draw(3u);
        pass.End();
    }

    // Upload Terrain Fragment UBO (448 B)
    {
        std::array<uint8_t, 448> u{};
        putVec2(u, 0, cam.bendCenter[0], cam.bendCenter[1]);
        putF32(u, 8, cam.curvature);
        putF32(u, 12, 0.0f); // uGroundMingle
        putMat4(u, 16, cam.lightVPFrag);
        putVec3(u, 80, toLight[0], toLight[1], toLight[2]);
        putVec3(u, 96, sunColor[0], sunColor[1], sunColor[2]);
        putVec3(u, 112, ambient[0], ambient[1], ambient[2]);
        putVec3(u, 128, bounce[0], bounce[1], bounce[2]);
        putVec3(u, 144, cam.eye[0], cam.eye[1], cam.eye[2]);
        putVec3(u, 160, fogColor[0], fogColor[1], fogColor[2]);
        putF32(u, 172, 0.0018f);
        putF32(u, 176, 180.0f);
        putF32(u, 180, 0.85f);
        putF32(u, 184, 1.0f / static_cast<float>(kShadowSize));
        putF32(u, 188, params.time);
        putF32(u, 192, params.cloudShadow);
        putF32(u, 196, 1.0f / 160.0f);
        putVec2(u, 200, 0.04f, 0.015f);
        putVec3(u, 208, skyZenith[0], skyZenith[1], skyZenith[2]);
        putVec3(u, 224, skyHorizon[0], skyHorizon[1], skyHorizon[2]);
        putVec3(u, 240, fogFar[0], fogFar[1], fogFar[2]);
        putVec2(u, 256, 260.0f, 700.0f);
        putI32(u, 264, params.ruinWorld ? 1 : 0); // uRuinSea
        putI32(u, 268, 0);     // uCrashSea
        putI32(u, 272, 1);     // uSeaState
        putI32(u, 276, 0);     // uFalls
        putI32(u, 280, 0);     // uBridges
        putF32(u, 312, 0.45f); // uWaterRefl
        putF32(u, 316, 0.85f); // uWaterSpec
        putF32(u, 320, 48.0f); // uWaterShininess
        putF32(u, 324, 0.55f); // uWaterRipple
        putF32(u, 328, 0.65f); // uShoreFoam
        putF32(u, 332, 0.55f); // uShallows
        putF32(u, 336, 0.40f); // uRiverFlow
        putF32(u, 340, 0.75f); // uWaveDetail
        putI32(u, 344, 0);     // uHeightDebug
        putMat4(u, 352, cam.view);
        putF32(u, 416, 0.35f); // uRelief
        putF32(u, 420, 0.06f); // uAo
        putF32(u, 424, 0.35f); // uForestAo
        terrainFragUbo_.upload(queue, u.data(), u.size());
    }

    // Pass 4: Curved Terrain MRT (terrain_lod.vert + world_terrain.frag, DrawIndexedIndirect)
    {
        std::array<wgpu::RenderPassColorAttachment, 2> cas{};
        cas[0].view = hdrColor_.defaultView();
        cas[0].loadOp = wgpu::LoadOp::Load;
        cas[0].storeOp = wgpu::StoreOp::Store;
        cas[1].view = normalBuf_.defaultView();
        cas[1].loadOp = wgpu::LoadOp::Load;
        cas[1].storeOp = wgpu::StoreOp::Store;

        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Load;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;

        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = cas.size();
        rpd.colorAttachments = cas.data();
        rpd.depthStencilAttachment = &da;

        gfx_wgpu::TerrainDrawParams dp{};
        std::memcpy(dp.viewProj, cam.viewProj, sizeof(dp.viewProj));
        dp.bendCenter[0] = cam.bendCenter[0];
        dp.bendCenter[1] = cam.bendCenter[1];
        dp.curvature = cam.curvature;
        dp.worldPx = kWorldPx;

        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetBindGroup(1, terrainFragBg_);
        for (uint32_t t = 0; t < gfx_wgpu::TerrainLodPipeline::kTierCount; ++t) {
            terrainLod_.drawTier(device, queue, pass, t, dp, hfHeight_.defaultView(), heightRepeatSampler_, terrainPipe_);
        }
        pass.End();
    }

    // Pass 5: Ground-conforming contact blobs (world_blob.{vert,frag})
    const uint32_t blobCount = std::min(static_cast<uint32_t>(params.blobs.size()), kMaxBlobs);
    if (blobCount > 0u) {
        std::vector<float> blobData(blobCount * 8u);
        for (uint32_t i = 0; i < blobCount; ++i) {
            const auto& b = params.blobs[i];
            blobData[i * 8u + 0u] = b.x;
            blobData[i * 8u + 1u] = b.z;
            blobData[i * 8u + 2u] = b.radiusX;
            blobData[i * 8u + 3u] = b.radiusZ;
            blobData[i * 8u + 4u] = b.strength;
            blobData[i * 8u + 5u] = b.depthBias;
            blobData[i * 8u + 6u] = b.isAir;
            blobData[i * 8u + 7u] = b.turnRad;
        }
        blobStorageBuf_.upload(queue, blobData.data(), blobData.size() * sizeof(float));

        std::array<uint8_t, 96> bv{};
        putVec2(bv, 0, cam.bendCenter[0], cam.bendCenter[1]);
        putF32(bv, 8, cam.curvature);
        putMat4(bv, 16, cam.viewProj);
        putVec3(bv, 80, cam.camFwd[0], cam.camFwd[1], cam.camFwd[2]);
        blobVertUbo_.upload(queue, bv.data(), bv.size());

        std::array<uint8_t, 16> bf{};
        putF32(bf, 0, params.blobXray);
        blobFragUbo_.upload(queue, bf.data(), bf.size());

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
        pass.Draw(blobCount * 216u); // 6*6 cells * 6 verts per blob
        pass.End();
    }

    // Pass 6: 3D upright OAM sprite billboards
    if (!params.sprites.empty()) {
        std::vector<WorldSpriteVertex> verts;
        std::vector<uint32_t> inds;
        verts.reserve(params.sprites.size() * 4u);
        inds.reserve(params.sprites.size() * 6u);

        for (const auto& sp : params.sprites) {
            const float half = sp.size * 0.5f;
            const float rx = cam.camRight[0] * half;
            const float rz = cam.camRight[2] * half;
            const float u0 = sp.hflip ? 1.0f : 0.0f;
            const float u1 = sp.hflip ? 0.0f : 1.0f;
            const float v0 = sp.vflip ? 1.0f : 0.0f;
            const float v1 = sp.vflip ? 0.0f : 1.0f;
            const float flags = static_cast<float>((sp.hflip ? 1 : 0) | (sp.vflip ? 2 : 0) | (sp.large ? 4 : 0));
            const uint32_t base = static_cast<uint32_t>(verts.size());

            verts.push_back({sp.x - rx, sp.yOffset + sp.size, sp.z - rz, u0, v0, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags});
            verts.push_back({sp.x + rx, sp.yOffset + sp.size, sp.z + rz, u1, v0, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags});
            verts.push_back({sp.x - rx, sp.yOffset,           sp.z - rz, u0, v1, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags});
            verts.push_back({sp.x + rx, sp.yOffset,           sp.z + rz, u1, v1, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags});

            inds.push_back(base + 0u); inds.push_back(base + 2u); inds.push_back(base + 1u);
            inds.push_back(base + 1u); inds.push_back(base + 2u); inds.push_back(base + 3u);
        }

        const uint64_t vBytes = verts.size() * sizeof(WorldSpriteVertex);
        const uint64_t iBytes = inds.size() * sizeof(uint32_t);
        if (vBytes > spriteVboCap_) {
            spriteVboCap_ = std::max<uint64_t>(vBytes, 4096u);
            spriteVbo_ = gfx_wgpu::Buffer::create(device, {spriteVboCap_, wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "world_spr_vbo"});
        }
        if (iBytes > spriteIboCap_) {
            spriteIboCap_ = std::max<uint64_t>(iBytes, 1024u);
            spriteIbo_ = gfx_wgpu::Buffer::create(device, {spriteIboCap_, wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst, "world_spr_ibo"});
        }
        spriteVbo_.upload(queue, verts.data(), vBytes);
        spriteIbo_.upload(queue, inds.data(), iBytes);

        std::array<uint8_t, 128> su{};
        putMat4(su, 0, cam.viewProj);
        putVec2(su, 64, cam.bendCenter[0], cam.bendCenter[1]);
        putF32(su, 72, cam.curvature);
        putU32(su, 76, params.objTileBase1);
        putVec3(su, 80, toLight[0], toLight[1], toLight[2]);
        putF32(su, 92, kWorldPx);
        putVec3(su, 96, sunColor[0], sunColor[1], sunColor[2]);
        putVec3(su, 112, ambient[0], ambient[1], ambient[2]);
        spriteUbo_.upload(queue, su.data(), su.size());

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
        pass.SetVertexBuffer(0, spriteVbo_.handle(), 0, vBytes);
        pass.SetIndexBuffer(spriteIbo_.handle(), wgpu::IndexFormat::Uint32, 0, iBytes);
        pass.DrawIndexed(static_cast<uint32_t>(inds.size()));
        pass.End();
    }

    // Pass 7: Tilt-shift DoF + Bloom + ACES filmic tonemap + vignette -> targetView
    {
        std::array<uint8_t, 32> pu{};
        putF32(pu, 0, 1.0f / static_cast<float>(renderW_));
        putF32(pu, 4, 1.0f / static_cast<float>(renderH_));
        putF32(pu, 8, cam.focalDepth);
        putF32(pu, 12, params.dofStrength);
        putF32(pu, 16, params.bloomStrength);
        postUbo_.upload(queue, pu.data(), pu.size());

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

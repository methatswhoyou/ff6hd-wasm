#include <SDL3/SDL.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "wgpu_context.hpp"
#include "wgpu_formats.hpp"
#include "wgpu_passes.hpp"
#include "wgpu_pipeline.hpp"
#include "wgpu_resources.hpp"

namespace {

using namespace gfx_wgpu;

struct SuiteState {
    Context ctx;
    UniformRingBuffer ubo;
    PipelineCache pipes;
    SamplerCache samplers;
    MipmapGenerator mips;
    BlitHelper blitter;
    int passed = 0;
    int failed = 0;
};

SuiteState gSuite;

bool nearByte(uint8_t got, int expected, int tol = 1) {
    return std::abs(static_cast<int>(got) - expected) <= tol;
}

float halfToFloat(uint16_t h) {
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s << 31;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            out = (s << 31) | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = (s << 31) | 0x7f800000u | (m << 13);
    } else {
        out = (s << 31) | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

void reportPass(const char* name) {
    ++gSuite.passed;
    std::printf("TEST_PASS %s\n", name);
    std::fflush(stdout);
}

void reportFail(const char* name, const std::string& reason) {
    ++gSuite.failed;
    std::printf("TEST_FAIL %s: %s\n", name, reason.c_str());
    std::fflush(stdout);
}

void finishSuite() {
    if (gSuite.ctx.uncapturedErrorCount() > 0) {
        std::printf("TEST_FAIL uncaptured_errors: count=%u last=%s\n",
                    gSuite.ctx.uncapturedErrorCount(), gSuite.ctx.lastError().c_str());
        ++gSuite.failed;
    }
    if (gSuite.failed == 0 && gSuite.passed == 6) {
        std::printf("ALL_WGPU_TESTS_PASSED (6/6)\n");
    } else {
        std::printf("WGPU_SUITE_DONE passed=%d failed=%d\n", gSuite.passed, gSuite.failed);
    }
    std::fflush(stdout);
}

// Forward declarations for chained async tests
void runTest2_MRT6();
void runTest3_SnesUtexAndPromotedStorage();
void runTest4_ComputeAtomicIndirect();
void runTest5_MipmapAndBlit();
void runTest6_PingPongBarrier();

// -----------------------------------------------------------------------------
// Test 1: render_uniform_ring
// -----------------------------------------------------------------------------
void runTest1_RenderUniformRing() {
    constexpr const char* kWgsl = R"(
struct Params {
    color: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Params;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return u.color;
}
)";

    const auto& dev = gSuite.ctx.device();
    const auto& q = gSuite.ctx.queue();

    ShaderProgram prog = ShaderProgram::fromWGSL(dev, kWgsl, "vs_main", "fs_main", "test1");
    prog.setUniformReflection(16, {{"color", {0, 16}}});

    wgpu::BindGroupLayoutEntry bglEntry{};
    bglEntry.binding = 0;
    bglEntry.visibility = wgpu::ShaderStage::Fragment;
    bglEntry.buffer.type = wgpu::BufferBindingType::Uniform;
    bglEntry.buffer.hasDynamicOffset = true;
    bglEntry.buffer.minBindingSize = 16;

    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = 1;
    bgld.entries = &bglEntry;
    wgpu::BindGroupLayout bgl = dev.CreateBindGroupLayout(&bgld);

    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    wgpu::PipelineLayout layout = dev.CreatePipelineLayout(&pld);

    wgpu::BindGroupEntry bgEntry{};
    bgEntry.binding = 0;
    bgEntry.buffer = gSuite.ubo.buffer();
    bgEntry.offset = 0;
    bgEntry.size = 16;

    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = bgl;
    bgd.entryCount = 1;
    bgd.entries = &bgEntry;
    wgpu::BindGroup bg = dev.CreateBindGroup(&bgd);

    gSuite.ubo.resetFrame();
    UniformSlice slice = gSuite.ubo.allocate(16);
    float col[4] = {0.25f, 0.50f, 0.75f, 1.0f};
    prog.writeUniforms(slice).setVec4("color", col);
    gSuite.ubo.flush(q);

    auto target = std::make_shared<Texture>(Texture::create(
        dev, {4, 4, 1, 1, 1, wgpu::TextureDimension::e2D, GlFormat::RGBA8, false, true, true, true, false, "t1_rt"}));
    Framebuffer fbo;
    fbo.setSize(4, 4);
    fbo.setColorAttachment(0, target->defaultView(), target->format());

    RenderPipelineKey key{};
    key.programId = prog.id();
    key.layoutHash = 1;
    key.colorCount = 1;
    key.colorTargets[0].format = target->format();
    wgpu::RenderPipeline pipe = gSuite.pipes.getOrCreateRender(dev, prog, layout, key);

    auto enc = gSuite.ctx.createEncoder("t1");
    {
        auto pass = fbo.beginRenderPass(enc);
        pass.SetPipeline(pipe);
        uint32_t dynOffset = slice.offset;
        pass.SetBindGroup(0, bg, 1, &dynOffset);
        pass.Draw(3);
        pass.End();
    }

    ReadbackPool::readTexture2D(
        dev, q, enc, *target, 0, 0,
        [target](bool ok, const std::vector<uint8_t>& data) {
            if (!ok || data.size() < 4) {
                reportFail("render_uniform_ring", "readback failed");
            } else if (nearByte(data[0], 64) && nearByte(data[1], 128) && nearByte(data[2], 191) && nearByte(data[3], 255)) {
                reportPass("render_uniform_ring");
            } else {
                reportFail("render_uniform_ring",
                           "got (" + std::to_string(data[0]) + "," + std::to_string(data[1]) + "," +
                               std::to_string(data[2]) + "," + std::to_string(data[3]) + ")");
            }
            runTest2_MRT6();
        });
}

// -----------------------------------------------------------------------------
// Test 2: mrt_6_targets_per_target_blend_mask
// -----------------------------------------------------------------------------
void runTest2_MRT6() {
    constexpr const char* kWgsl = R"(
struct FragOut {
    @location(0) t0: vec4<f32>,
    @location(1) t1: vec4<f32>,
    @location(2) t2: vec4<f32>,
    @location(3) t3: vec4<f32>,
    @location(4) t4: vec4<f32>,
    @location(5) t5: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main() -> FragOut {
    var o: FragOut;
    o.t0 = vec4<f32>(0.25, 0.25, 0.0, 1.0);
    o.t1 = vec4<f32>(0.1, 0.2, 0.3, 1.0);
    o.t2 = vec4<f32>(0.4, 0.5, 0.6, 1.0);
    o.t3 = vec4<f32>(0.7, 0.8, 0.9, 1.0);
    o.t4 = vec4<f32>(1.0, 0.0, 1.0, 1.0);
    // Write full white, but mask on target 5 is Red | Alpha only.
    o.t5 = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    return o;
}
)";

    const auto& dev = gSuite.ctx.device();
    const auto& q = gSuite.ctx.queue();

    ShaderProgram prog = ShaderProgram::fromWGSL(dev, kWgsl, "vs_main", "fs_main", "test2_mrt6");
    wgpu::PipelineLayoutDescriptor pld{};
    wgpu::PipelineLayout layout = dev.CreatePipelineLayout(&pld);

    auto rts = std::make_shared<std::array<Texture, 6>>();
    Framebuffer fbo;
    fbo.setSize(4, 4);
    for (uint32_t i = 0; i < 6; ++i) {
        (*rts)[i] = Texture::create(
            dev, {4, 4, 1, 1, 1, wgpu::TextureDimension::e2D, GlFormat::RGBA8, false, true, true, true, false, "mrt"});
        fbo.setColorAttachment(i, (*rts)[i].defaultView(), (*rts)[i].format());
    }

    RenderPipelineKey key{};
    key.programId = prog.id();
    key.layoutHash = 2;
    key.colorCount = 6;
    for (uint32_t i = 0; i < 6; ++i) {
        key.colorTargets[i].format = wgpu::TextureFormat::RGBA8Unorm;
        key.colorTargets[i].writeMask = wgpu::ColorWriteMask::All;
    }
    // Target 0: additive blend (over clear color 0.25, 0.50, 0.0, 0.0 -> expect 0.50, 0.75, 0.0, 1.0)
    key.colorTargets[0].blendEnabled = true;
    key.colorTargets[0].blend = ColorTargetDesc::additiveBlend();
    // Target 5: Red | Alpha mask (over clear color 0.0, 0.50, 0.50, 0.0 -> expect 1.0, 0.50, 0.50, 1.0)
    key.colorTargets[5].writeMask = wgpu::ColorWriteMask::Red | wgpu::ColorWriteMask::Alpha;

    wgpu::RenderPipeline pipe = gSuite.pipes.getOrCreateRender(dev, prog, layout, key);

    std::array<wgpu::Color, 6> clears{};
    clears[0] = {0.25, 0.50, 0.0, 0.0};
    clears[5] = {0.0, 0.50, 0.50, 0.0};

    auto enc = gSuite.ctx.createEncoder("t2");
    {
        auto pass = fbo.beginRenderPass(enc, clears, 0x3Fu);
        pass.SetPipeline(pipe);
        pass.Draw(3);
        pass.End();
    }

    ReadbackPool::readTexture2D(
        dev, q, enc, (*rts)[0], 0, 0,
        [rts](bool ok0, const std::vector<uint8_t>& d0) {
            auto enc2 = gSuite.ctx.createEncoder("t2_rb5");
            ReadbackPool::readTexture2D(
                gSuite.ctx.device(), gSuite.ctx.queue(), enc2, (*rts)[5], 0, 0,
                [ok0, d0](bool ok5, const std::vector<uint8_t>& d5) {
                    if (!ok0 || !ok5 || d0.size() < 4 || d5.size() < 4) {
                        reportFail("mrt_6_targets_per_target_blend_mask", "readback failed");
                    } else {
                        bool t0Ok = nearByte(d0[0], 128, 2) && nearByte(d0[1], 191, 2) && nearByte(d0[2], 0, 2) && nearByte(d0[3], 255, 1);
                        bool t5Ok = nearByte(d5[0], 255, 1) && nearByte(d5[1], 128, 2) && nearByte(d5[2], 128, 2) && nearByte(d5[3], 255, 1);
                        if (t0Ok && t5Ok) {
                            reportPass("mrt_6_targets_per_target_blend_mask");
                        } else {
                            reportFail("mrt_6_targets_per_target_blend_mask",
                                       "t0=(" + std::to_string(d0[0]) + "," + std::to_string(d0[1]) + "," + std::to_string(d0[2]) + "," + std::to_string(d0[3]) +
                                           ") t5=(" + std::to_string(d5[0]) + "," + std::to_string(d5[1]) + "," + std::to_string(d5[2]) + "," + std::to_string(d5[3]) + ")");
                        }
                    }
                    runTest3_SnesUtexAndPromotedStorage();
                });
        });
}

// -----------------------------------------------------------------------------
// Test 3: snes_utexture2d_and_promoted_storage
// -----------------------------------------------------------------------------
void runTest3_SnesUtexAndPromotedStorage() {
    constexpr const char* kCompWgsl = R"(
@group(0) @binding(0) var uSnes: texture_2d<u32>;
@group(0) @binding(1) var uOutRG8: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var uOutR16UI: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(4, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let px = vec2<i32>(i32(gid.x), 0);
    let bgr = textureLoad(uSnes, px, 0).r;
    let r = f32(bgr & 31u) / 31.0;
    let g = f32((bgr >> 5u) & 31u) / 31.0;
    let b = f32((bgr >> 10u) & 31u) / 31.0;
    textureStore(uOutRG8, px, vec4<f32>(r, g, b, 1.0));
    textureStore(uOutR16UI, px, vec4<u32>(bgr, 0u, 0u, 0u));
}
)";

    const auto& dev = gSuite.ctx.device();
    const auto& q = gSuite.ctx.queue();

    // Sampled R16Uint (unpromoted) simulating SNES CGRAM BGR555
    Texture snes = Texture::create(
        dev, {4, 1, 1, 1, 1, wgpu::TextureDimension::e2D, GlFormat::R16UI, false, false, true, false, true, "snes_cgram"});
    uint16_t bgr555[4] = {0x001Fu, 0x03E0u, 0x7C00u, 0x7FFFu};  // R, G, B, White
    snes.upload2D(q, bgr555, 2);

    // Storage RG8 -> promoted to RGBA8Unorm; storage R16UI -> promoted to R32Uint
    auto outRg8 = std::make_shared<Texture>(Texture::create(
        dev, {4, 1, 1, 1, 1, wgpu::TextureDimension::e2D, GlFormat::RG8, true, false, true, true, false, "out_rg8"}));
    auto outR16 = std::make_shared<Texture>(Texture::create(
        dev, {4, 1, 1, 1, 1, wgpu::TextureDimension::e2D, GlFormat::R16UI, true, false, true, true, false, "out_r16ui"}));

    bool promotedOk = outRg8->wasPromoted() && outRg8->format() == wgpu::TextureFormat::RGBA8Unorm &&
                      outR16->wasPromoted() && outR16->format() == wgpu::TextureFormat::R32Uint;

    std::array<wgpu::BindGroupLayoutEntry, 3> bglE{};
    bglE[0].binding = 0;
    bglE[0].visibility = wgpu::ShaderStage::Compute;
    bglE[0].texture.sampleType = wgpu::TextureSampleType::Uint;
    bglE[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;

    bglE[1].binding = 1;
    bglE[1].visibility = wgpu::ShaderStage::Compute;
    bglE[1].storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
    bglE[1].storageTexture.format = outRg8->format();
    bglE[1].storageTexture.viewDimension = wgpu::TextureViewDimension::e2D;

    bglE[2].binding = 2;
    bglE[2].visibility = wgpu::ShaderStage::Compute;
    bglE[2].storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
    bglE[2].storageTexture.format = outR16->format();
    bglE[2].storageTexture.viewDimension = wgpu::TextureViewDimension::e2D;

    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = bglE.size();
    bgld.entries = bglE.data();
    wgpu::BindGroupLayout bgl = dev.CreateBindGroupLayout(&bgld);

    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    wgpu::PipelineLayout layout = dev.CreatePipelineLayout(&pld);

    ShaderProgram prog = ShaderProgram::fromComputeWGSL(dev, kCompWgsl, "main", "test3_comp");
    wgpu::ComputePipeline pipe = gSuite.pipes.getOrCreateCompute(dev, prog, layout);

    std::array<wgpu::BindGroupEntry, 3> bgE{};
    bgE[0].binding = 0;
    bgE[0].textureView = snes.defaultView();
    bgE[1].binding = 1;
    bgE[1].textureView = outRg8->defaultView();
    bgE[2].binding = 2;
    bgE[2].textureView = outR16->defaultView();

    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = bgl;
    bgd.entryCount = bgE.size();
    bgd.entries = bgE.data();
    wgpu::BindGroup bg = dev.CreateBindGroup(&bgd);

    auto enc = gSuite.ctx.createEncoder("t3");
    {
        auto cpass = enc.BeginComputePass();
        cpass.SetPipeline(pipe);
        cpass.SetBindGroup(0, bg);
        cpass.DispatchWorkgroups(1, 1, 1);
        cpass.End();
    }

    ReadbackPool::readTexture2D(
        dev, q, enc, *outRg8, 0, 0,
        [outR16, promotedOk](bool okA, const std::vector<uint8_t>& dA) {
            auto enc2 = gSuite.ctx.createEncoder("t3_rb2");
            ReadbackPool::readTexture2D(
                gSuite.ctx.device(), gSuite.ctx.queue(), enc2, *outR16, 0, 0,
                [okA, dA, promotedOk](bool okB, const std::vector<uint8_t>& dB) {
                    if (!promotedOk || !okA || !okB || dA.size() < 16 || dB.size() < 16) {
                        reportFail("snes_utexture2d_and_promoted_storage", "promotion or readback failed");
                    } else {
                        uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                        std::memcpy(&v0, dB.data() + 0, 4);
                        std::memcpy(&v1, dB.data() + 4, 4);
                        std::memcpy(&v2, dB.data() + 8, 4);
                        std::memcpy(&v3, dB.data() + 12, 4);
                        bool rgbOk = nearByte(dA[0], 255) && nearByte(dA[1], 0) && nearByte(dA[5], 255) &&
                                     nearByte(dA[10], 255) && nearByte(dA[12], 255) && nearByte(dA[15], 255);
                        bool uOk = (v0 == 0x001Fu && v1 == 0x03E0u && v2 == 0x7C00u && v3 == 0x7FFFu);
                        if (rgbOk && uOk) {
                            reportPass("snes_utexture2d_and_promoted_storage");
                        } else {
                            reportFail("snes_utexture2d_and_promoted_storage", "decoded pixel mismatch");
                        }
                    }
                    runTest4_ComputeAtomicIndirect();
                });
        });
}

// -----------------------------------------------------------------------------
// Test 4: compute_atomic_indirect_draw (mirrors post/bokeh_extract.comp)
// -----------------------------------------------------------------------------
void runTest4_ComputeAtomicIndirect() {
    constexpr const char* kCompWgsl = R"(
struct DrawArgs {
    vertexCount: u32,
    instanceCount: u32,
    firstVertex: u32,
    firstInstance: u32,
};
@group(0) @binding(0) var<storage, read_write> draws: array<DrawArgs>;
var<workgroup> mask: atomic<u32>;

@compute @workgroup_size(4, 1, 1)
fn main(@builtin(local_invocation_index) idx: u32) {
    if (idx == 0u) {
        atomicStore(&mask, 0u);
    }
    workgroupBarrier();
    if (idx == 0u || idx == 2u) {
        atomicOr(&mask, 1u << idx);
    }
    workgroupBarrier();
    if (idx == 0u) {
        let count = countOneBits(atomicLoad(&mask));
        // Emit 2 separate indirect draws using portable firstVertex (0 vs 3) so no optional
        // indirect-first-instance feature is required in core WebGPU.
        draws[0] = DrawArgs(3u, 1u, 0u, 0u);
        draws[1] = DrawArgs(3u, count - 1u, 3u, 0u);
    }
}
)";

    constexpr const char* kVertFragWgsl = R"(
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) id: u32,
};
@vertex
fn vs_main(@builtin(vertex_index) v: u32) -> VsOut {
    var out: VsOut;
    let drawId = select(0u, 1u, v >= 3u);
    let lv = v % 3u;
    var x: f32;
    var y: f32;
    if (drawId == 0u) {
        if (lv == 0u) { x = -1.0; y = -1.0; }
        else if (lv == 1u) { x = 0.0; y = -1.0; }
        else { x = 0.0; y = 3.0; }
    } else {
        if (lv == 0u) { x = 0.0; y = -1.0; }
        else if (lv == 1u) { x = 1.0; y = -1.0; }
        else { x = 1.0; y = 3.0; }
    }
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.id = drawId;
    return out;
}
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (in.id == 0u) { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }
    return vec4<f32>(0.0, 0.0, 1.0, 1.0);
}
)";

    const auto& dev = gSuite.ctx.device();
    const auto& q = gSuite.ctx.queue();

    Buffer indirectBuf = Buffer::create(
        dev, {32, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect | wgpu::BufferUsage::CopySrc, "indirect_draws"});

    wgpu::BindGroupLayoutEntry bglE{};
    bglE.binding = 0;
    bglE.visibility = wgpu::ShaderStage::Compute;
    bglE.buffer.type = wgpu::BufferBindingType::Storage;
    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = 1;
    bgld.entries = &bglE;
    wgpu::BindGroupLayout bgl = dev.CreateBindGroupLayout(&bgld);

    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    wgpu::PipelineLayout cLayout = dev.CreatePipelineLayout(&pld);

    ShaderProgram cProg = ShaderProgram::fromComputeWGSL(dev, kCompWgsl, "main", "t4_comp");
    wgpu::ComputePipeline cPipe = gSuite.pipes.getOrCreateCompute(dev, cProg, cLayout);

    wgpu::BindGroupEntry bgE{};
    bgE.binding = 0;
    bgE.buffer = indirectBuf.handle();
    bgE.size = 32;
    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = bgl;
    bgd.entryCount = 1;
    bgd.entries = &bgE;
    wgpu::BindGroup bg = dev.CreateBindGroup(&bgd);

    auto target = std::make_shared<Texture>(Texture::create(
        dev, {8, 4, 1, 1, 1, wgpu::TextureDimension::e2D, GlFormat::RGBA8, false, true, true, true, false, "t4_rt"}));
    Framebuffer fbo;
    fbo.setSize(8, 4);
    fbo.setColorAttachment(0, target->defaultView(), target->format());

    ShaderProgram rProg = ShaderProgram::fromWGSL(dev, kVertFragWgsl, "vs_main", "fs_main", "t4_render");
    wgpu::PipelineLayoutDescriptor rpld{};
    wgpu::PipelineLayout rLayout = dev.CreatePipelineLayout(&rpld);
    RenderPipelineKey key{};
    key.programId = rProg.id();
    key.layoutHash = 4;
    key.colorCount = 1;
    key.colorTargets[0].format = target->format();
    wgpu::RenderPipeline rPipe = gSuite.pipes.getOrCreateRender(dev, rProg, rLayout, key);

    auto enc = gSuite.ctx.createEncoder("t4");
    {
        auto cpass = enc.BeginComputePass();
        cpass.SetPipeline(cPipe);
        cpass.SetBindGroup(0, bg);
        cpass.DispatchWorkgroups(1, 1, 1);
        cpass.End();
    }
    {
        auto rpass = fbo.beginRenderPass(enc);
        rpass.SetPipeline(rPipe);
        MultiDrawHelper::drawArraysIndirectLoop(rpass, indirectBuf, 2, 16, 0);
        rpass.End();
    }

    ReadbackPool::readTexture2D(
        dev, q, enc, *target, 0, 0,
        [target](bool ok, const std::vector<uint8_t>& data) {
            if (!ok || data.size() < 8 * 4 * 4) {
                reportFail("compute_atomic_indirect_draw", "readback failed");
            } else {
                // Sample bottom row: x=2 (left half -> red), x=6 (right half -> blue)
                const size_t row = 3 * 8 * 4;
                const uint8_t* left = &data[row + 2 * 4];
                const uint8_t* right = &data[row + 6 * 4];
                bool lOk = nearByte(left[0], 255) && nearByte(left[2], 0);
                bool rOk = nearByte(right[0], 0) && nearByte(right[2], 255);
                if (lOk && rOk) {
                    reportPass("compute_atomic_indirect_draw");
                } else {
                    reportFail("compute_atomic_indirect_draw",
                               "left=(" + std::to_string(left[0]) + "," + std::to_string(left[2]) +
                                   ") right=(" + std::to_string(right[0]) + "," + std::to_string(right[2]) + ")");
                }
            }
            runTest5_MipmapAndBlit();
        });
}

// -----------------------------------------------------------------------------
// Test 5: mipmap_and_blit
// -----------------------------------------------------------------------------
void runTest5_MipmapAndBlit() {
    const auto& dev = gSuite.ctx.device();
    const auto& q = gSuite.ctx.queue();

    auto mipTex = std::make_shared<Texture>(Texture::create(
        dev, {4, 4, 1, 3, 1, wgpu::TextureDimension::e2D, GlFormat::RGBA8, false, true, true, true, true, "t5_mip"}));

    // 4x4 red/blue checkerboard -> average should be (128, 0, 128, 255) at mip 2 (1x1)
    uint8_t pixels[4 * 4 * 4];
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            uint8_t* p = &pixels[(y * 4 + x) * 4];
            bool red = ((x + y) & 1) == 0;
            p[0] = red ? 255 : 0;
            p[1] = 0;
            p[2] = red ? 0 : 255;
            p[3] = 255;
        }
    }
    mipTex->upload2D(q, pixels, 4, 0, 0);

    auto f16Dst = std::make_shared<Texture>(Texture::create(
        dev, {2, 2, 1, 1, 1, wgpu::TextureDimension::e2D, GlFormat::RGBA16F, false, true, true, true, false, "t5_blit"}));

    auto enc = gSuite.ctx.createEncoder("t5");
    gSuite.mips.generate(dev, enc, *mipTex);
    gSuite.blitter.blit(dev, enc, mipTex->createLayerView(2, 0, 1, 1), f16Dst->defaultView(), f16Dst->format(), true);

    ReadbackPool::readTexture2D(
        dev, q, enc, *mipTex, 2, 0,
        [mipTex, f16Dst](bool okMip, const std::vector<uint8_t>& dMip) {
            auto enc2 = gSuite.ctx.createEncoder("t5_rb2");
            ReadbackPool::readTexture2D(
                gSuite.ctx.device(), gSuite.ctx.queue(), enc2, *f16Dst, 0, 0,
                [okMip, dMip](bool okBlit, const std::vector<uint8_t>& dBlit) {
                    if (!okMip || !okBlit || dMip.size() < 4 || dBlit.size() < 8) {
                        reportFail("mipmap_and_blit", "readback failed");
                    } else {
                        uint16_t hR = 0, hG = 0, hB = 0, hA = 0;
                        std::memcpy(&hR, dBlit.data() + 0, 2);
                        std::memcpy(&hG, dBlit.data() + 2, 2);
                        std::memcpy(&hB, dBlit.data() + 4, 2);
                        std::memcpy(&hA, dBlit.data() + 6, 2);
                        float fR = halfToFloat(hR), fG = halfToFloat(hG), fB = halfToFloat(hB), fA = halfToFloat(hA);
                        bool mipOk = nearByte(dMip[0], 128, 3) && nearByte(dMip[1], 0, 2) &&
                                     nearByte(dMip[2], 128, 3) && nearByte(dMip[3], 255, 1);
                        bool blitOk = std::fabs(fR - 0.5f) < 0.05f && std::fabs(fG) < 0.02f &&
                                      std::fabs(fB - 0.5f) < 0.05f && std::fabs(fA - 1.0f) < 0.02f;
                        if (mipOk && blitOk) {
                            reportPass("mipmap_and_blit");
                        } else {
                            reportFail("mipmap_and_blit",
                                       "mip=(" + std::to_string(dMip[0]) + "," + std::to_string(dMip[2]) +
                                           ") blit=(" + std::to_string(fR) + "," + std::to_string(fB) + ")");
                        }
                    }
                    runTest6_PingPongBarrier();
                });
        });
}

// -----------------------------------------------------------------------------
// Test 6: texture_barrier_ping_pong
// -----------------------------------------------------------------------------
void runTest6_PingPongBarrier() {
    constexpr const char* kPassAWgsl = R"(
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.2, 0.4, 0.6, 1.0);
}
)";

    constexpr const char* kPassBWgsl = R"(
@group(0) @binding(0) var uPrev: texture_2d<f32>;
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}
@fragment
fn fs_main(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(uPrev, vec2<i32>(fragPos.xy), 0);
    return vec4<f32>(clamp(c.rgb * 2.0, vec3<f32>(0.0), vec3<f32>(1.0)), c.a);
}
)";

    const auto& dev = gSuite.ctx.device();
    const auto& q = gSuite.ctx.queue();

    auto pp = std::make_shared<PingPongPair>(PingPongPair::create(dev, 4, 4, GlFormat::RGBA8, "t6_pp"));

    // Pass A -> writeTex()
    ShaderProgram pA = ShaderProgram::fromWGSL(dev, kPassAWgsl, "vs_main", "fs_main", "t6_a");
    wgpu::PipelineLayoutDescriptor pldA{};
    wgpu::PipelineLayout layA = dev.CreatePipelineLayout(&pldA);
    RenderPipelineKey keyA{};
    keyA.programId = pA.id();
    keyA.layoutHash = 60;
    keyA.colorCount = 1;
    keyA.colorTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    wgpu::RenderPipeline pipeA = gSuite.pipes.getOrCreateRender(dev, pA, layA, keyA);

    // Pass B -> reads A, writes B
    wgpu::BindGroupLayoutEntry bglE{};
    bglE.binding = 0;
    bglE.visibility = wgpu::ShaderStage::Fragment;
    bglE.texture.sampleType = wgpu::TextureSampleType::Float;
    bglE.texture.viewDimension = wgpu::TextureViewDimension::e2D;
    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = 1;
    bgld.entries = &bglE;
    wgpu::BindGroupLayout bglB = dev.CreateBindGroupLayout(&bgld);
    wgpu::PipelineLayoutDescriptor pldB{};
    pldB.bindGroupLayoutCount = 1;
    pldB.bindGroupLayouts = &bglB;
    wgpu::PipelineLayout layB = dev.CreatePipelineLayout(&pldB);

    ShaderProgram pB = ShaderProgram::fromWGSL(dev, kPassBWgsl, "vs_main", "fs_main", "t6_b");
    RenderPipelineKey keyB{};
    keyB.programId = pB.id();
    keyB.layoutHash = 61;
    keyB.colorCount = 1;
    keyB.colorTargets[0].format = wgpu::TextureFormat::RGBA8Unorm;
    wgpu::RenderPipeline pipeB = gSuite.pipes.getOrCreateRender(dev, pB, layB, keyB);

    auto enc = gSuite.ctx.createEncoder("t6");
    {
        auto pass = pp->writeFbo().beginRenderPass(enc);
        pass.SetPipeline(pipeA);
        pass.Draw(3);
        pass.End();
    }
    pp->swap();

    wgpu::BindGroupEntry bgE{};
    bgE.binding = 0;
    bgE.textureView = pp->readTex().defaultView();
    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = bglB;
    bgd.entryCount = 1;
    bgd.entries = &bgE;
    wgpu::BindGroup bgB = dev.CreateBindGroup(&bgd);
    {
        auto pass = pp->writeFbo().beginRenderPass(enc);
        pass.SetPipeline(pipeB);
        pass.SetBindGroup(0, bgB);
        pass.Draw(3);
        pass.End();
    }

    ReadbackPool::readTexture2D(
        dev, q, enc, pp->writeTex(), 0, 0,
        [pp](bool ok, const std::vector<uint8_t>& d) {
            if (!ok || d.size() < 4) {
                reportFail("texture_barrier_ping_pong", "readback failed");
            } else if (nearByte(d[0], 102, 2) && nearByte(d[1], 204, 2) && nearByte(d[2], 255, 1) && nearByte(d[3], 255, 1)) {
                reportPass("texture_barrier_ping_pong");
            } else {
                reportFail("texture_barrier_ping_pong",
                           "got (" + std::to_string(d[0]) + "," + std::to_string(d[1]) + "," +
                               std::to_string(d[2]) + "," + std::to_string(d[3]) + ")");
            }
            finishSuite();
        });
}

}  // namespace

int main() {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::printf("TEST_FAIL sdl_init: %s\n", SDL_GetError());
        return 1;
    }

    gSuite.ctx.initAsync(nullptr, [](bool ok, const std::string& err) {
        if (!ok) {
            std::printf("TEST_FAIL wgpu_init: %s\n", err.c_str());
            std::fflush(stdout);
            return;
        }
        gSuite.ubo = UniformRingBuffer::create(gSuite.ctx.device(), 1024u * 1024u);
        gSuite.mips.init(gSuite.ctx.device());
        gSuite.blitter.init(gSuite.ctx.device());
        runTest1_RenderUniformRing();
    });

    // Return cleanly without spinning; -sEXIT_RUNTIME=0 keeps runtime alive for async callbacks.
    return 0;
}

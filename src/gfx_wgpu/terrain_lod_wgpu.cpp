#include "terrain_lod_wgpu.hpp"

#include <cassert>
#include <cstring>
#include <vector>

namespace gfx_wgpu {

namespace {

constexpr const char* kTerrainCullWgsl = R"(
struct CullParams {
    cullVP: mat4x4<f32>,
    camPos: vec3<f32>,
    lodScale: f32,
    patchOrigin: vec2<f32>,
    patchSize: f32,
    patchCount: u32,
    minH: f32,
    maxH: f32,
    bendCenter: vec2<f32>,
    curvature: f32,
    worldPx: f32,
    stageAnchor: vec3<f32>,
    stageEnabled: u32,
};

struct TerrainPatch {
    originXZ: vec2<f32>,
    patchSize: f32,
    subdivN: f32,
};

struct DrawIndexedIndirect {
    indexCount: u32,
    instanceCount: atomic<u32>,
    firstIndex: u32,
    baseVertex: i32,
    firstInstance: u32,
};

@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var uHeight: texture_2d<f32>;
@group(0) @binding(2) var uHeightSamp: sampler;
@group(0) @binding(3) var<storage, read_write> visiblePatches: array<TerrainPatch>;
@group(0) @binding(4) var<storage, read_write> drawArgs: array<DrawIndexedIndirect>;
@group(0) @binding(5) var<storage, read> tierMeta: array<vec4<u32>>;

fn bendWorld(p: vec3<f32>) -> vec3<f32> {
    let d = p.xz - params.bendCenter;
    return vec3<f32>(p.x, p.y - params.curvature * dot(d, d), p.z);
}

fn terrainHeight(xz: vec2<f32>) -> f32 {
    let h = textureSampleLevel(uHeight, uHeightSamp, xz / params.worldPx, 0.0);
    return h.r + h.g;
}

fn edgeLevel(a: vec2<f32>, b: vec2<f32>) -> f32 {
    let m = 0.5 * (a + b);
    if (params.stageEnabled != 0u) {
        let local = (m - params.stageAnchor.xy) * params.stageAnchor.z + vec2<f32>(456.0, 272.0);
        if (all(local >= vec2<f32>(-96.0)) && all(local < vec2<f32>(1120.0))) {
            return 64.0;
        }
    }
    let hm = terrainHeight(m);
    let d = distance(params.camPos, bendWorld(vec3<f32>(m.x, hm, m.y)));
    let edgeLen = distance(a, b);
    return clamp(edgeLen * params.lodScale / max(d, 1.0), 1.0, 64.0);
}

fn isOutside(c0: vec2<f32>, c1: vec2<f32>, c2: vec2<f32>, c3: vec2<f32>) -> bool {
    var pts: array<vec4<f32>, 8>;
    let corners = array<vec2<f32>, 4>(c0, c1, c2, c3);
    for (var i = 0u; i < 4u; i = i + 1u) {
        pts[i] = params.cullVP * vec4<f32>(bendWorld(vec3<f32>(corners[i].x, params.minH, corners[i].y)), 1.0);
        pts[i + 4u] = params.cullVP * vec4<f32>(bendWorld(vec3<f32>(corners[i].x, params.maxH, corners[i].y)), 1.0);
    }
    for (var k = 0u; k < 3u; k = k + 1u) {
        var allLo = true;
        var allHi = true;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let v = pts[i][k];
            let w = pts[i].w;
            allLo = allLo && (v < -w);
            allHi = allHi && (v > w);
        }
        if (allLo || allHi) {
            return true;
        }
    }
    return false;
}

fn selectTier(level: f32) -> u32 {
    if (level <= 1.5) { return 0u; }
    if (level <= 3.0) { return 1u; }
    if (level <= 6.0) { return 2u; }
    if (level <= 12.0) { return 3u; }
    if (level <= 24.0) { return 4u; }
    if (level <= 48.0) { return 5u; }
    return 6u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.patchCount * params.patchCount;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let px = idx % params.patchCount;
    let py = idx / params.patchCount;
    let origin = params.patchOrigin + vec2<f32>(f32(px), f32(py)) * params.patchSize;
    let c0 = origin;
    let c1 = origin + vec2<f32>(params.patchSize, 0.0);
    let c2 = origin + vec2<f32>(0.0, params.patchSize);
    let c3 = origin + vec2<f32>(params.patchSize, params.patchSize);

    if (isOutside(c0, c1, c2, c3)) {
        return;
    }

    let e0 = edgeLevel(c0, c2);
    let e1 = edgeLevel(c0, c1);
    let e2 = edgeLevel(c1, c3);
    let e3 = edgeLevel(c2, c3);
    let maxLevel = max(max(e0, e1), max(e2, e3));
    let tier = selectTier(maxLevel);

    let tierInfo = tierMeta[tier];
    let slot = atomicAdd(&drawArgs[tier].instanceCount, 1u);
    if (slot < tierInfo.y) {
        visiblePatches[tierInfo.x + slot] = TerrainPatch(origin, params.patchSize, f32(tierInfo.w));
    }
}
)";

constexpr const char* kTerrainLodVertWgsl = R"(
struct TerrainDrawParams {
    viewProj: mat4x4<f32>,
    bendCenter: vec2<f32>,
    curvature: f32,
    worldPx: f32,
    tierBaseOffset: u32,
    subdivN: u32,
    _pad: vec2<u32>,
};

struct TerrainPatch {
    originXZ: vec2<f32>,
    patchSize: f32,
    subdivN: f32,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) vWorld: vec3<f32>,
};

@group(0) @binding(0) var<uniform> params: TerrainDrawParams;
@group(0) @binding(1) var uHeight: texture_2d<f32>;
@group(0) @binding(2) var uHeightSamp: sampler;
@group(0) @binding(3) var<storage, read> visiblePatches: array<TerrainPatch>;

fn bendWorld(p: vec3<f32>) -> vec3<f32> {
    let d = p.xz - params.bendCenter;
    return vec3<f32>(p.x, p.y - params.curvature * dot(d, d), p.z);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vIdx: u32,
    @builtin(instance_index) instIdx: u32
) -> VsOut {
    let patchRec = visiblePatches[params.tierBaseOffset + instIdx];
    let stride = params.subdivN + 1u;
    let gx = vIdx % stride;
    let gy = vIdx / stride;
    let uv = vec2<f32>(f32(gx), f32(gy)) / f32(params.subdivN);
    let xz = patchRec.originXZ + uv * patchRec.patchSize;
    let h = textureSampleLevel(uHeight, uHeightSamp, xz / params.worldPx, 0.0);
    let w = vec3<f32>(xz.x, h.r + h.g, xz.y);

    var clip = params.viewProj * vec4<f32>(bendWorld(w), 1.0);
    clip.z = clip.z * 0.5 + clip.w * 0.5;

    var out: VsOut;
    out.pos = clip;
    out.vWorld = w;
    return out;
}
)";

constexpr uint32_t kDrawParamsStride = 256u;

}  // namespace

const char* TerrainLodPipeline::cullWgslSource() { return kTerrainCullWgsl; }
const char* TerrainLodPipeline::vertWgslSource() { return kTerrainLodVertWgsl; }

void TerrainLodPipeline::init(const wgpu::Device& device, uint32_t maxPatchesPerTier) {
    maxPatchesPerTier_ = maxPatchesPerTier;
    wgpu::Queue queue = device.GetQueue();

    // 1. Prebuild static unit-quad grid index buffers for N in {1, 2, 4, 8, 16, 32, 64}.
    std::array<uint32_t, kTierCount * 4> tierMeta{};
    for (uint32_t t = 0; t < kTierCount; ++t) {
        const uint32_t n = kTierSubdiv[t];
        const uint32_t stride = n + 1u;
        std::vector<uint32_t> indices;
        indices.reserve(static_cast<size_t>(n) * n * 6u);
        for (uint32_t y = 0; y < n; ++y) {
            for (uint32_t x = 0; x < n; ++x) {
                const uint32_t i0 = y * stride + x;
                const uint32_t i1 = i0 + 1u;
                const uint32_t i2 = i0 + stride;
                const uint32_t i3 = i2 + 1u;
                // CCW winding
                indices.push_back(i0);
                indices.push_back(i2);
                indices.push_back(i1);
                indices.push_back(i1);
                indices.push_back(i2);
                indices.push_back(i3);
            }
        }
        indexCounts_[t] = static_cast<uint32_t>(indices.size());
        const uint64_t bytes = static_cast<uint64_t>(indices.size()) * sizeof(uint32_t);
        indexBuffers_[t] = Buffer::create(
            device, {bytes, wgpu::BufferUsage::Index | wgpu::BufferUsage::CopyDst, "terrain_tier_idx"});
        indexBuffers_[t].upload(queue, indices.data(), bytes);

        tierMeta[t * 4u + 0u] = t * maxPatchesPerTier_;
        tierMeta[t * 4u + 1u] = maxPatchesPerTier_;
        tierMeta[t * 4u + 2u] = indexCounts_[t];
        tierMeta[t * 4u + 3u] = n;
    }

    const uint64_t patchesBytes = static_cast<uint64_t>(kTierCount) * maxPatchesPerTier_ * 16u;
    visiblePatchesBuf_ = Buffer::create(
        device, {patchesBytes, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopySrc, "terrain_visible_patches"});

    drawArgsBuf_ = Buffer::create(
        device,
        {kTierCount * sizeof(TerrainDrawIndirectArgs),
         wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect | wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc,
         "terrain_draw_args"});

    tierMetaBuf_ = Buffer::create(
        device, {sizeof(tierMeta), wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst, "terrain_tier_meta"});
    tierMetaBuf_.upload(queue, tierMeta.data(), sizeof(tierMeta));

    cullParamsBuf_ = Buffer::create(
        device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "terrain_cull_params"});
    // Allocate 7 aligned slices so all tiers can be drawn within a single command buffer without overwriting.
    drawParamsBuf_ = Buffer::create(
        device, {kTierCount * kDrawParamsStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "terrain_draw_params"});

    resetDrawArgs(queue);

    // 2. Compile shaders
    {
        wgpu::ShaderSourceWGSL src{};
        src.code = kTerrainCullWgsl;
        wgpu::ShaderModuleDescriptor sd{};
        sd.nextInChain = &src;
        sd.label = "terrain_cull_wgsl";
        cullShader_ = device.CreateShaderModule(&sd);
    }
    {
        wgpu::ShaderSourceWGSL src{};
        src.code = kTerrainLodVertWgsl;
        wgpu::ShaderModuleDescriptor sd{};
        sd.nextInChain = &src;
        sd.label = "terrain_lod_vert_wgsl";
        vertShader_ = device.CreateShaderModule(&sd);
    }

    // 3. Cull BGL & pipeline
    std::array<wgpu::BindGroupLayoutEntry, 6> cE{};
    cE[0].binding = 0;
    cE[0].visibility = wgpu::ShaderStage::Compute;
    cE[0].buffer.type = wgpu::BufferBindingType::Uniform;
    cE[1].binding = 1;
    cE[1].visibility = wgpu::ShaderStage::Compute;
    cE[1].texture.sampleType = wgpu::TextureSampleType::Float;
    cE[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    cE[2].binding = 2;
    cE[2].visibility = wgpu::ShaderStage::Compute;
    cE[2].sampler.type = wgpu::SamplerBindingType::Filtering;
    cE[3].binding = 3;
    cE[3].visibility = wgpu::ShaderStage::Compute;
    cE[3].buffer.type = wgpu::BufferBindingType::Storage;
    cE[4].binding = 4;
    cE[4].visibility = wgpu::ShaderStage::Compute;
    cE[4].buffer.type = wgpu::BufferBindingType::Storage;
    cE[5].binding = 5;
    cE[5].visibility = wgpu::ShaderStage::Compute;
    cE[5].buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;

    wgpu::BindGroupLayoutDescriptor cBgld{};
    cBgld.entryCount = cE.size();
    cBgld.entries = cE.data();
    cullBgl_ = device.CreateBindGroupLayout(&cBgld);

    wgpu::PipelineLayoutDescriptor cPld{};
    cPld.bindGroupLayoutCount = 1;
    cPld.bindGroupLayouts = &cullBgl_;
    wgpu::PipelineLayout cLayout = device.CreatePipelineLayout(&cPld);

    wgpu::ComputePipelineDescriptor cpd{};
    cpd.layout = cLayout;
    cpd.compute.module = cullShader_;
    cpd.compute.entryPoint = "main";
    cullPipeline_ = device.CreateComputePipeline(&cpd);

    // 4. Draw BGL (group 0 consumed by terrain_lod.vert.wgsl)
    std::array<wgpu::BindGroupLayoutEntry, 4> dE{};
    dE[0].binding = 0;
    dE[0].visibility = wgpu::ShaderStage::Vertex;
    dE[0].buffer.type = wgpu::BufferBindingType::Uniform;
    dE[1].binding = 1;
    dE[1].visibility = wgpu::ShaderStage::Vertex;
    dE[1].texture.sampleType = wgpu::TextureSampleType::Float;
    dE[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    dE[2].binding = 2;
    dE[2].visibility = wgpu::ShaderStage::Vertex;
    dE[2].sampler.type = wgpu::SamplerBindingType::Filtering;
    dE[3].binding = 3;
    dE[3].visibility = wgpu::ShaderStage::Vertex;
    dE[3].buffer.type = wgpu::BufferBindingType::ReadOnlyStorage;

    wgpu::BindGroupLayoutDescriptor dBgld{};
    dBgld.entryCount = dE.size();
    dBgld.entries = dE.data();
    drawBgl_ = device.CreateBindGroupLayout(&dBgld);
}

void TerrainLodPipeline::resetDrawArgs(const wgpu::Queue& queue) const {
    std::array<TerrainDrawIndirectArgs, kTierCount> args{};
    for (uint32_t t = 0; t < kTierCount; ++t) {
        args[t].indexCount = indexCounts_[t];
        args[t].instanceCount = 0;
        args[t].firstIndex = 0;
        args[t].baseVertex = 0;
        args[t].firstInstance = 0;
    }
    drawArgsBuf_.upload(queue, args.data(), sizeof(args));
}

void TerrainLodPipeline::dispatchCull(const wgpu::Device& device, const wgpu::Queue& queue,
                                      const wgpu::CommandEncoder& encoder,
                                      const TerrainCullParams& params,
                                      const wgpu::TextureView& heightView,
                                      const wgpu::Sampler& heightSampler) const {
    cullParamsBuf_.upload(queue, &params, sizeof(params));

    if (!cullBg_ || cachedCullView_ != heightView.Get() || cachedCullSampler_ != heightSampler.Get()) {
        std::array<wgpu::BindGroupEntry, 6> e{};
        e[0].binding = 0;
        e[0].buffer = cullParamsBuf_.handle();
        e[0].size = sizeof(TerrainCullParams);
        e[1].binding = 1;
        e[1].textureView = heightView;
        e[2].binding = 2;
        e[2].sampler = heightSampler;
        e[3].binding = 3;
        e[3].buffer = visiblePatchesBuf_.handle();
        e[3].size = visiblePatchesBuf_.size();
        e[4].binding = 4;
        e[4].buffer = drawArgsBuf_.handle();
        e[4].size = drawArgsBuf_.size();
        e[5].binding = 5;
        e[5].buffer = tierMetaBuf_.handle();
        e[5].size = tierMetaBuf_.size();

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = cullBgl_;
        bgd.entryCount = e.size();
        bgd.entries = e.data();
        cullBg_ = device.CreateBindGroup(&bgd);
        cachedCullView_ = heightView.Get();
        cachedCullSampler_ = heightSampler.Get();
        ++bgCreateCount_;
    }

    const uint32_t totalPatches = params.patchCount * params.patchCount;
    const uint32_t wgCount = (totalPatches + 63u) / 64u;
    if (wgCount == 0u) return;

    auto cpass = encoder.BeginComputePass();
    cpass.SetPipeline(cullPipeline_);
    cpass.SetBindGroup(0, cullBg_);
    cpass.DispatchWorkgroups(wgCount, 1, 1);
    cpass.End();
}

void TerrainLodPipeline::drawTier(const wgpu::Device& device, const wgpu::Queue& queue,
                                  const wgpu::RenderPassEncoder& pass, uint32_t tier,
                                  const TerrainDrawParams& baseParams,
                                  const wgpu::TextureView& heightView,
                                  const wgpu::Sampler& heightSampler,
                                  const wgpu::RenderPipeline& renderPipeline) const {
    assert(tier < kTierCount);
    TerrainDrawParams dp = baseParams;
    dp.tierBaseOffset = tierBaseOffset(tier);
    dp.subdivN = kTierSubdiv[tier];

    const uint64_t paramOff = static_cast<uint64_t>(tier) * kDrawParamsStride;
    drawParamsBuf_.upload(queue, &dp, sizeof(dp), paramOff);

    if (!drawBgs_[tier] || cachedDrawViews_[tier] != heightView.Get() || cachedDrawSamplers_[tier] != heightSampler.Get()) {
        std::array<wgpu::BindGroupEntry, 4> e{};
        e[0].binding = 0;
        e[0].buffer = drawParamsBuf_.handle();
        e[0].offset = paramOff;
        e[0].size = sizeof(TerrainDrawParams);
        e[1].binding = 1;
        e[1].textureView = heightView;
        e[2].binding = 2;
        e[2].sampler = heightSampler;
        e[3].binding = 3;
        e[3].buffer = visiblePatchesBuf_.handle();
        e[3].size = visiblePatchesBuf_.size();

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = drawBgl_;
        bgd.entryCount = e.size();
        bgd.entries = e.data();
        drawBgs_[tier] = device.CreateBindGroup(&bgd);
        cachedDrawViews_[tier] = heightView.Get();
        cachedDrawSamplers_[tier] = heightSampler.Get();
        ++bgCreateCount_;
    }

    pass.SetPipeline(renderPipeline);
    pass.SetBindGroup(0, drawBgs_[tier]);
    pass.SetIndexBuffer(indexBuffers_[tier].handle(), wgpu::IndexFormat::Uint32);
    pass.DrawIndexedIndirect(drawArgsBuf_.handle(), static_cast<uint64_t>(tier) * sizeof(TerrainDrawIndirectArgs));
}

}  // namespace gfx_wgpu

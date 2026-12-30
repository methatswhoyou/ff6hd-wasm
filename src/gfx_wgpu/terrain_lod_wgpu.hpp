#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <webgpu/webgpu_cpp.h>

#include "wgpu_resources.hpp"

namespace gfx_wgpu {

struct alignas(16) TerrainCullParams {
    float cullVP[16] = {};
    float camPos[3] = {0.0f, 0.0f, 0.0f};
    float lodScale = 128.0f;
    float patchOrigin[2] = {0.0f, 0.0f};
    float patchSize = 64.0f;
    uint32_t patchCount = 4;
    float minH = 0.0f;
    float maxH = 64.0f;
    float bendCenter[2] = {0.0f, 0.0f};
    float curvature = 0.0f;
    float worldPx = 256.0f;
    float _pad0[2] = {0.0f, 0.0f};
    float stageAnchor[3] = {0.0f, 0.0f, 1.0f};
    uint32_t stageEnabled = 0;
};
static_assert(offsetof(TerrainCullParams, stageAnchor) == 128u &&
                  offsetof(TerrainCullParams, stageEnabled) == 140u &&
                  sizeof(TerrainCullParams) == 144u,
              "TerrainCullParams must match WGSL CullParams layout");

struct alignas(16) TerrainDrawParams {
    float viewProj[16] = {};
    float bendCenter[2] = {0.0f, 0.0f};
    float curvature = 0.0f;
    float worldPx = 256.0f;
    uint32_t tierBaseOffset = 0;
    uint32_t subdivN = 1;
    uint32_t _pad[2] = {0, 0};
};

// Matches DrawIndexedIndirect layout in terrain_cull.comp.wgsl (20 bytes).
struct TerrainDrawIndirectArgs {
    uint32_t indexCount = 0;
    uint32_t instanceCount = 0;
    uint32_t firstIndex = 0;
    int32_t baseVertex = 0;
    uint32_t firstInstance = 0;
};

// Compute-based frustum cull + discrete LOD instanced grid replacement for
// world/terrain.{vert,tesc,tese} (the only tessellation stage in ff6hd).
class TerrainLodPipeline {
public:
    static constexpr uint32_t kTierCount = 7u;
    static constexpr std::array<uint32_t, kTierCount> kTierSubdiv = {1u, 2u, 4u, 8u, 16u, 32u, 64u};

    void init(const wgpu::Device& device, uint32_t maxPatchesPerTier = 256u);

    // Resets per-tier instanceCount to 0 before dispatchCull.
    void resetDrawArgs(const wgpu::Queue& queue) const;

    // Dispatches terrain_cull.comp.wgsl for a patchCount x patchCount grid.
    void dispatchCull(const wgpu::Device& device, const wgpu::Queue& queue,
                      const wgpu::CommandEncoder& encoder,
                      const TerrainCullParams& params,
                      const wgpu::TextureView& heightView,
                      const wgpu::Sampler& heightSampler) const;

    // Draws all visible patches in a single LOD tier using DrawIndexedIndirect (firstInstance = 0).
    void drawTier(const wgpu::Device& device, const wgpu::Queue& queue,
                  const wgpu::RenderPassEncoder& pass, uint32_t tier,
                  const TerrainDrawParams& baseParams,
                  const wgpu::TextureView& heightView,
                  const wgpu::Sampler& heightSampler,
                  const wgpu::RenderPipeline& renderPipeline) const;

    wgpu::BindGroupLayout drawBindGroupLayout() const { return drawBgl_; }
    const Buffer& drawArgsBuffer() const { return drawArgsBuf_; }
    const Buffer& visiblePatchesBuffer() const { return visiblePatchesBuf_; }
    uint32_t maxPatchesPerTier() const { return maxPatchesPerTier_; }
    uint32_t tierBaseOffset(uint32_t tier) const { return tier * maxPatchesPerTier_; }
    const wgpu::ShaderModule& vertexShaderModule() const { return vertShader_; }
    uint64_t bindGroupCreateCount() const { return bgCreateCount_; }

    static const char* cullWgslSource();
    static const char* vertWgslSource();

private:
    uint32_t maxPatchesPerTier_ = 256u;
    std::array<Buffer, kTierCount> indexBuffers_{};
    std::array<uint32_t, kTierCount> indexCounts_{};
    Buffer visiblePatchesBuf_;
    Buffer drawArgsBuf_;
    Buffer tierMetaBuf_;
    Buffer cullParamsBuf_;
    Buffer drawParamsBuf_;
    wgpu::ShaderModule cullShader_;
    wgpu::ShaderModule vertShader_;
    wgpu::BindGroupLayout cullBgl_;
    wgpu::BindGroupLayout drawBgl_;
    wgpu::ComputePipeline cullPipeline_;

    mutable WGPUTextureView cachedCullView_ = nullptr;
    mutable WGPUSampler cachedCullSampler_ = nullptr;
    mutable wgpu::BindGroup cullBg_;
    mutable std::array<WGPUTextureView, kTierCount> cachedDrawViews_{};
    mutable std::array<WGPUSampler, kTierCount> cachedDrawSamplers_{};
    mutable std::array<wgpu::BindGroup, kTierCount> drawBgs_{};
    mutable uint64_t bgCreateCount_ = 0u;
};

}  // namespace gfx_wgpu

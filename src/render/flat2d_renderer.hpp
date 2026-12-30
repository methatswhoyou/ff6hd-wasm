#pragma once

#include <cstdint>
#include <unordered_map>
#include <webgpu/webgpu_cpp.h>

#include "../gfx_wgpu/wgpu_resources.hpp"
#include "snes_gpu_state.hpp"

namespace render {

// Executes the real Phase 3 generated WGSL shaders:
//   - common_fullscreen.vert.wgsl (@group(0) empty)
//   - flat2d.frag.wgsl (@group(1) uComposite, uComposite_samp, FF6Uniforms)
//   - aa_native.comp.wgsl (@group(0) uSnesMemory, uCgram, uOam, uOamHi, aaOut, FF6Uniforms)
class Flat2DRenderer {
public:
    bool init(const wgpu::Device& device,
              const char* fullscreenVertWgsl,
              const char* flat2dFragWgsl,
              const char* aaNativeCompWgsl,
              wgpu::TextureFormat targetFormat);

    // Ensures a render pipeline exists for targetFormat (rebuilds if surface format differs from offscreen test format).
    wgpu::RenderPipeline getOrCreateRenderPipeline(const wgpu::Device& device,
                                                   wgpu::TextureFormat targetFormat);

    void dispatchAaNative(const wgpu::Device& device, const wgpu::Queue& queue,
                          const wgpu::CommandEncoder& encoder,
                          const SnesGpuState& snesGpu,
                          uint32_t aaKind, uint32_t base0, uint32_t base1,
                          uint32_t sliceCount) const;

    void renderToTarget(const wgpu::Device& device, const wgpu::Queue& queue,
                        const wgpu::CommandEncoder& encoder,
                        const SnesGpuState& snesGpu,
                        const wgpu::TextureView& targetView,
                        wgpu::TextureFormat targetFormat,
                        uint32_t outW, uint32_t outH,
                        float sharpness = 2.0f);

    const gfx_wgpu::Texture& aaOutTexture() const { return aaOutTex_; }
    uint64_t bindGroupCreateCount() const { return bgCreateCount_; }
    uint64_t pipelineCreateCount() const { return pipeCreateCount_; }

private:
    wgpu::ShaderModule vertMod_;
    wgpu::ShaderModule fragMod_;
    wgpu::ShaderModule aaCompMod_;

    wgpu::BindGroupLayout emptyBgl0_;
    wgpu::BindGroup emptyBg0_;
    wgpu::BindGroupLayout fragBgl1_;
    wgpu::PipelineLayout renderLayout_;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> renderPipes_;

    wgpu::BindGroupLayout aaBgl0_;
    wgpu::ComputePipeline aaPipe_;

    wgpu::Sampler linearSampler_;
    gfx_wgpu::Buffer flatUbo_;
    gfx_wgpu::Buffer aaUbo_;
    gfx_wgpu::Texture aaOutTex_;
    wgpu::TextureView aaOutArrayView_;

    mutable WGPUTexture cachedAaKey_ = nullptr;
    mutable wgpu::BindGroup aaBg0_;
    WGPUTexture cachedFlatKey_ = nullptr;
    wgpu::BindGroup flatBg1_;
    mutable uint64_t bgCreateCount_ = 0u;
    uint64_t pipeCreateCount_ = 0u;
};

}  // namespace render

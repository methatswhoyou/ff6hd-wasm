#pragma once

#include <cstdint>
#include <unordered_map>
#include <webgpu/webgpu_cpp.h>

#include "../gfx_wgpu/wgpu_resources.hpp"

namespace render {

struct PostParams {
    float exposure = 1.15f;
    float bloomThreshold = 0.65f;
    float bloomKnee = 0.35f;
    float bloomStrength = 0.42f;
    float lutStrength = 0.65f;
    bool useCinemaLut = true;
    float vignette = 0.32f;
    float grain = 0.0f;
    float grainSeed = 0.0f;
    float brightness = 1.0f;
};

// Real ff6hd post-processing pipeline using Phase 3 generated WGSL shaders:
//   post_bloom_down.frag.wgsl (3-level downsample pyramid)
//   post_bloom_up.frag.wgsl   (2-level tent upsample)
//   post_final.frag.wgsl      (bloom, 16x16x16 3D LUT grading, vignette, grain, dither)
class PostPipeline {
public:
    bool init(const wgpu::Device& device,
              const char* bloomDownWgsl,
              const char* bloomUpWgsl,
              const char* finalWgsl,
              uint32_t renderW,
              uint32_t renderH,
              wgpu::TextureFormat targetFormat);

    wgpu::RenderPipeline getOrCreateFinalPipeline(const wgpu::Device& device,
                                                  wgpu::TextureFormat targetFormat);

    void render(const wgpu::Device& device,
                const wgpu::Queue& queue,
                const wgpu::CommandEncoder& encoder,
                const wgpu::TextureView& hdrView,
                const wgpu::TextureView& targetView,
                wgpu::TextureFormat targetFormat,
                const PostParams& params);

    bool isReady() const { return ready_; }
    uint64_t bindGroupCreateCount() const { return bgCreateCount_; }
    uint64_t pipelineCreateCount() const { return pipeCreateCount_; }

private:
    bool ready_ = false;
    uint32_t renderW_ = 512u;
    uint32_t renderH_ = 448u;
    uint32_t w0_ = 256u, h0_ = 224u;
    uint32_t w1_ = 128u, h1_ = 112u;
    uint32_t w2_ = 64u,  h2_ = 56u;

    gfx_wgpu::Texture bloom0_;
    gfx_wgpu::Texture bloom1_;
    gfx_wgpu::Texture bloom2_;
    gfx_wgpu::Texture bloomUp1_;
    gfx_wgpu::Texture bloomUp0_;

    gfx_wgpu::Texture lutIdentity_;
    gfx_wgpu::Texture lutCinema_;
    gfx_wgpu::Texture dummyBlack_;

    wgpu::Sampler linearSampler_;

    gfx_wgpu::Buffer downUbo_;  // 3 * 256 B aligned slices
    gfx_wgpu::Buffer upUbo_;    // 2 * 256 B aligned slices
    gfx_wgpu::Buffer finalUbo_; // 560 B

    wgpu::BindGroupLayout emptyBgl_;
    wgpu::BindGroup emptyBg_;
    wgpu::BindGroupLayout downBgl1_;
    wgpu::RenderPipeline downPipe_;

    wgpu::BindGroupLayout upBgl1_;
    wgpu::RenderPipeline upPipe_;

    wgpu::BindGroupLayout finalBgl1_;
    wgpu::PipelineLayout finalLayout_;
    wgpu::ShaderModule fsVertMod_;
    wgpu::ShaderModule finalMod_;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> finalPipes_;

    WGPUTextureView cachedDown0View_ = nullptr;
    wgpu::BindGroup downBg0_;
    wgpu::BindGroup downBg1_;
    wgpu::BindGroup downBg2_;
    wgpu::BindGroup upBg0_;
    wgpu::BindGroup upBg1_;

    WGPUTextureView cachedFinalHdrView_ = nullptr;
    wgpu::BindGroup finalBgIdentity_;
    wgpu::BindGroup finalBgCinema_;

    uint64_t bgCreateCount_ = 0u;
    uint64_t pipeCreateCount_ = 0u;
};

}  // namespace render

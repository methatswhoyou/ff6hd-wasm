#pragma once

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "wgpu_resources.hpp"

namespace gfx_wgpu {

// Replaces glGenerateTextureMipmap (9 callers in ff6hd) via WGSL fullscreen-triangle linear downsample.
class MipmapGenerator {
public:
    void init(const wgpu::Device& device);
    void generate(const wgpu::Device& device, const wgpu::CommandEncoder& encoder, const Texture& tex);

private:
    wgpu::RenderPipeline getPipeline(const wgpu::Device& device, wgpu::TextureFormat fmt);

    wgpu::ShaderModule shader_;
    wgpu::BindGroupLayout bgl_;
    wgpu::PipelineLayout layout_;
    wgpu::Sampler linearSampler_;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> pipelines_;
};

// Replaces glBlitNamedFramebuffer across differing sizes/formats via WGSL fullscreen-triangle blit.
class BlitHelper {
public:
    void init(const wgpu::Device& device);
    void blit(const wgpu::Device& device, const wgpu::CommandEncoder& encoder,
              const wgpu::TextureView& srcView, const wgpu::TextureView& dstView,
              wgpu::TextureFormat dstFormat, bool linearFilter = true);

private:
    wgpu::RenderPipeline getPipeline(const wgpu::Device& device, wgpu::TextureFormat fmt);

    wgpu::ShaderModule shader_;
    wgpu::BindGroupLayout bgl_;
    wgpu::PipelineLayout layout_;
    wgpu::Sampler linearSampler_;
    wgpu::Sampler nearestSampler_;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> pipelines_;
};

// Async staging-buffer readback pool replacing glReadPixels / glGetTextureImage / glGetNamedBufferSubData.
class ReadbackPool {
public:
    using DataCallback = std::function<void(bool ok, const std::vector<uint8_t>& data)>;

    // Records CopyTextureToBuffer, submits encoder, and invokes callback with tightly-packed row bytes.
    static void readTexture2D(const wgpu::Device& device, const wgpu::Queue& queue,
                              wgpu::CommandEncoder& encoder, const Texture& tex,
                              uint32_t mipLevel, uint32_t layer, DataCallback cb);

    // Records CopyBufferToBuffer, submits encoder, and invokes callback with copied bytes.
    static void readBuffer(const wgpu::Device& device, const wgpu::Queue& queue,
                           wgpu::CommandEncoder& encoder, const Buffer& buf,
                           uint64_t offset, uint64_t size, DataCallback cb);
};

// Lowers glMultiDrawArraysIndirect / glMultiDrawElementsIndirect (1 caller each) to looped WebGPU indirect draws.
namespace MultiDrawHelper {

void drawArraysIndirectLoop(const wgpu::RenderPassEncoder& pass, const Buffer& indirectBuf,
                            uint32_t drawCount, uint64_t stride = 16, uint64_t baseOffset = 0);

void drawElementsIndirectLoop(const wgpu::RenderPassEncoder& pass, const Buffer& indirectBuf,
                              uint32_t drawCount, uint64_t stride = 20, uint64_t baseOffset = 0);

}  // namespace MultiDrawHelper

}  // namespace gfx_wgpu

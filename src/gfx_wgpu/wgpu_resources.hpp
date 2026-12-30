#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "wgpu_formats.hpp"

namespace gfx_wgpu {

struct BufferDesc {
    uint64_t size = 0;
    wgpu::BufferUsage usage = wgpu::BufferUsage::None;
    const char* label = nullptr;
};

class Buffer {
public:
    Buffer() = default;
    static Buffer create(const wgpu::Device& device, const BufferDesc& desc);

    bool valid() const { return static_cast<bool>(handle_); }
    const wgpu::Buffer& handle() const { return handle_; }
    uint64_t size() const { return size_; }

    void upload(const wgpu::Queue& queue, const void* data, uint64_t byteSize, uint64_t offset = 0) const;
    void copyTo(const wgpu::CommandEncoder& encoder, const Buffer& dst, uint64_t size,
                uint64_t srcOffset = 0, uint64_t dstOffset = 0) const;
    void clear(const wgpu::CommandEncoder& encoder, uint64_t offset = 0, uint64_t byteSize = 0) const;

private:
    wgpu::Buffer handle_;
    uint64_t size_ = 0;
};

struct TextureDesc {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depthOrLayers = 1;
    uint32_t mipLevels = 1;
    uint32_t sampleCount = 1;
    wgpu::TextureDimension dimension = wgpu::TextureDimension::e2D;
    GlFormat format = GlFormat::RGBA8;
    bool storage = false;
    bool renderAttachment = false;
    bool sampled = true;
    bool copySrc = true;
    bool copyDst = true;
    const char* label = nullptr;
};

class Texture {
public:
    Texture() = default;
    static Texture create(const wgpu::Device& device, const TextureDesc& desc);

    bool valid() const { return static_cast<bool>(handle_); }
    const wgpu::Texture& handle() const { return handle_; }
    const wgpu::TextureView& defaultView() const { return defaultView_; }
    const FormatInfo& formatInfo() const { return fmtInfo_; }
    wgpu::TextureFormat format() const { return fmtInfo_.wgpuFormat; }
    uint32_t width() const { return desc_.width; }
    uint32_t height() const { return desc_.height; }
    uint32_t depthOrLayers() const { return desc_.depthOrLayers; }
    uint32_t mipLevels() const { return desc_.mipLevels; }
    uint32_t sampleCount() const { return desc_.sampleCount; }
    bool wasPromoted() const { return fmtInfo_.promoted; }

    wgpu::TextureView createLayerView(uint32_t mipLevel, uint32_t layer = 0,
                                      uint32_t mipCount = 1, uint32_t layerCount = 1) const;

    // Uploads tightly-packed pixel data for a 2D mip/layer, handling 256-byte row alignment padding automatically.
    void upload2D(const wgpu::Queue& queue, const void* data, uint32_t srcBytesPerPixel = 0,
                  uint32_t mipLevel = 0, uint32_t layer = 0) const;

    void upload3D(const wgpu::Queue& queue, const void* data, uint32_t srcBytesPerPixel = 0,
                  uint32_t mipLevel = 0) const;

    static uint32_t alignRowPitch(uint32_t unpaddedBytesPerRow);

private:
    TextureDesc desc_{};
    FormatInfo fmtInfo_{};
    wgpu::Texture handle_;
    wgpu::TextureView defaultView_;
};

struct SamplerDesc {
    wgpu::FilterMode minFilter = wgpu::FilterMode::Linear;
    wgpu::FilterMode magFilter = wgpu::FilterMode::Linear;
    wgpu::MipmapFilterMode mipFilter = wgpu::MipmapFilterMode::Linear;
    wgpu::AddressMode wrapU = wgpu::AddressMode::ClampToEdge;
    wgpu::AddressMode wrapV = wgpu::AddressMode::ClampToEdge;
    wgpu::AddressMode wrapW = wgpu::AddressMode::ClampToEdge;
    wgpu::CompareFunction compare = wgpu::CompareFunction::Undefined;
    uint16_t maxAnisotropy = 1;

    bool operator==(const SamplerDesc& o) const = default;
};

class SamplerCache {
public:
    wgpu::Sampler get(const wgpu::Device& device, const SamplerDesc& desc);
    void clear() { cache_.clear(); }

private:
    struct KeyHash {
        size_t operator()(const SamplerDesc& d) const noexcept;
    };
    std::unordered_map<SamplerDesc, wgpu::Sampler, KeyHash> cache_;
};

// Mirrors gl::Framebuffer (0x114b1d0): up to 6 color targets (opening/storm_flash.frag) + optional MSAA resolve + depth.
class Framebuffer {
public:
    static constexpr uint32_t kMaxColorAttachments = 6;

    void setColorAttachment(uint32_t slot, wgpu::TextureView view, wgpu::TextureFormat format,
                            wgpu::TextureView resolveTarget = nullptr);
    void setDepthAttachment(wgpu::TextureView view, wgpu::TextureFormat format);
    void setSize(uint32_t width, uint32_t height) {
        width_ = width;
        height_ = height;
    }

    uint32_t colorCount() const { return colorCount_; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    wgpu::TextureFormat colorFormat(uint32_t slot) const { return colorFormats_[slot]; }
    wgpu::TextureFormat depthFormat() const { return depthFormat_; }
    bool hasDepth() const { return static_cast<bool>(depthView_); }

    // clearMask bit i clears color attachment i; bit 31 clears depth.
    wgpu::RenderPassEncoder beginRenderPass(
        const wgpu::CommandEncoder& encoder,
        const std::array<wgpu::Color, kMaxColorAttachments>& clearColors = {},
        uint32_t clearColorMask = 0x3Fu,
        bool clearDepth = true,
        float depthClearValue = 1.0f,
        const char* label = nullptr) const;

private:
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t colorCount_ = 0;
    std::array<wgpu::TextureView, kMaxColorAttachments> colorViews_{};
    std::array<wgpu::TextureView, kMaxColorAttachments> resolveViews_{};
    std::array<wgpu::TextureFormat, kMaxColorAttachments> colorFormats_{};
    wgpu::TextureView depthView_;
    wgpu::TextureFormat depthFormat_ = wgpu::TextureFormat::Undefined;
};

// Ping-pong attachment pair replacing glTextureBarrier (used in 2 functions: 0x10fc550, 0x10b62e0).
class PingPongPair {
public:
    static PingPongPair create(const wgpu::Device& device, uint32_t width, uint32_t height,
                               GlFormat format = GlFormat::RGBA8, const char* label = "pingpong");

    Texture& readTex() { return tex_[readIdx_]; }
    Texture& writeTex() { return tex_[1u - readIdx_]; }
    const Texture& readTex() const { return tex_[readIdx_]; }
    const Texture& writeTex() const { return tex_[1u - readIdx_]; }
    Framebuffer& writeFbo() { return fbo_[1u - readIdx_]; }
    void swap() { readIdx_ = 1u - readIdx_; }

private:
    std::array<Texture, 2> tex_{};
    std::array<Framebuffer, 2> fbo_{};
    uint32_t readIdx_ = 0;
};

}  // namespace gfx_wgpu

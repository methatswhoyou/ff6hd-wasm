#include "wgpu_resources.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>

namespace gfx_wgpu {

Buffer Buffer::create(const wgpu::Device& device, const BufferDesc& desc) {
    Buffer b;
    b.size_ = desc.size;
    wgpu::BufferDescriptor bd{};
    bd.size = desc.size;
    bd.usage = desc.usage;
    if (desc.label) bd.label = desc.label;
    b.handle_ = device.CreateBuffer(&bd);
    return b;
}

void Buffer::upload(const wgpu::Queue& queue, const void* data, uint64_t byteSize, uint64_t offset) const {
    if (!handle_ || !data || byteSize == 0) return;
    queue.WriteBuffer(handle_, offset, data, byteSize);
}

void Buffer::copyTo(const wgpu::CommandEncoder& encoder, const Buffer& dst, uint64_t size,
                    uint64_t srcOffset, uint64_t dstOffset) const {
    encoder.CopyBufferToBuffer(handle_, srcOffset, dst.handle_, dstOffset, size);
}

void Buffer::clear(const wgpu::CommandEncoder& encoder, uint64_t offset, uint64_t byteSize) const {
    uint64_t sz = (byteSize == 0) ? (size_ - offset) : byteSize;
    encoder.ClearBuffer(handle_, offset, sz);
}

uint32_t Texture::alignRowPitch(uint32_t unpaddedBytesPerRow) {
    constexpr uint32_t kAlign = 256u;
    return ((unpaddedBytesPerRow + kAlign - 1u) / kAlign) * kAlign;
}

Texture Texture::create(const wgpu::Device& device, const TextureDesc& desc) {
    Texture t;
    t.desc_ = desc;
    t.fmtInfo_ = resolveFormat(desc.format, desc.storage);

    wgpu::TextureUsage usage = wgpu::TextureUsage::None;
    if (desc.sampled) usage |= wgpu::TextureUsage::TextureBinding;
    if (desc.storage) usage |= wgpu::TextureUsage::StorageBinding;
    if (desc.renderAttachment) usage |= wgpu::TextureUsage::RenderAttachment;
    if (desc.copySrc) usage |= wgpu::TextureUsage::CopySrc;
    if (desc.copyDst) usage |= wgpu::TextureUsage::CopyDst;

    wgpu::TextureDescriptor td{};
    td.dimension = desc.dimension;
    td.size = {desc.width, desc.height, desc.depthOrLayers};
    td.mipLevelCount = desc.mipLevels;
    td.sampleCount = desc.sampleCount;
    td.format = t.fmtInfo_.wgpuFormat;
    td.usage = usage;
    if (desc.label) td.label = desc.label;

    t.handle_ = device.CreateTexture(&td);
    if (t.handle_) {
        t.defaultView_ = t.handle_.CreateView(nullptr);
    }
    return t;
}

wgpu::TextureView Texture::createLayerView(uint32_t mipLevel, uint32_t layer,
                                           uint32_t mipCount, uint32_t layerCount) const {
    wgpu::TextureViewDescriptor vd{};
    vd.format = fmtInfo_.wgpuFormat;
    vd.dimension = (layerCount > 1) ? wgpu::TextureViewDimension::e2DArray : wgpu::TextureViewDimension::e2D;
    vd.baseMipLevel = mipLevel;
    vd.mipLevelCount = mipCount;
    vd.baseArrayLayer = layer;
    vd.arrayLayerCount = layerCount;
    return handle_.CreateView(&vd);
}

void Texture::upload2D(const wgpu::Queue& queue, const void* data, uint32_t srcBytesPerPixel,
                       uint32_t mipLevel, uint32_t layer) const {
    if (!handle_ || !data) return;
    const uint32_t w = std::max(1u, desc_.width >> mipLevel);
    const uint32_t h = std::max(1u, desc_.height >> mipLevel);
    const uint32_t bpp = srcBytesPerPixel ? srcBytesPerPixel : fmtInfo_.bytesPerPixel;
    const uint32_t unpadded = w * bpp;
    const uint32_t padded = alignRowPitch(unpadded);

    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = handle_;
    dst.mipLevel = mipLevel;
    dst.origin = {0, 0, layer};
    dst.aspect = wgpu::TextureAspect::All;

    wgpu::Extent3D extent{w, h, 1};
    wgpu::TexelCopyBufferLayout layout{};
    layout.offset = 0;
    layout.rowsPerImage = h;

    if (h == 1 || unpadded == padded) {
        layout.bytesPerRow = (h == 1) ? padded : unpadded;
        queue.WriteTexture(&dst, data, static_cast<size_t>(unpadded) * h, &layout, &extent);
    } else {
        std::vector<uint8_t> scratch(static_cast<size_t>(padded) * h, 0);
        const auto* src = static_cast<const uint8_t*>(data);
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(scratch.data() + static_cast<size_t>(y) * padded,
                        src + static_cast<size_t>(y) * unpadded, unpadded);
        }
        layout.bytesPerRow = padded;
        queue.WriteTexture(&dst, scratch.data(), scratch.size(), &layout, &extent);
    }
}

void Texture::upload3D(const wgpu::Queue& queue, const void* data, uint32_t srcBytesPerPixel,
                       uint32_t mipLevel) const {
    if (!handle_ || !data) return;
    const uint32_t w = std::max(1u, desc_.width >> mipLevel);
    const uint32_t h = std::max(1u, desc_.height >> mipLevel);
    const uint32_t d = std::max(1u, desc_.depthOrLayers >> mipLevel);
    const uint32_t bpp = srcBytesPerPixel ? srcBytesPerPixel : fmtInfo_.bytesPerPixel;
    const uint32_t unpadded = w * bpp;
    const uint32_t padded = alignRowPitch(unpadded);

    std::vector<uint8_t> scratch(static_cast<size_t>(padded) * h * d, 0);
    const auto* src = static_cast<const uint8_t*>(data);
    for (uint32_t z = 0; z < d; ++z) {
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(scratch.data() + (static_cast<size_t>(z) * h + y) * padded,
                        src + (static_cast<size_t>(z) * h + y) * unpadded, unpadded);
        }
    }

    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = handle_;
    dst.mipLevel = mipLevel;
    dst.origin = {0, 0, 0};
    dst.aspect = wgpu::TextureAspect::All;

    wgpu::TexelCopyBufferLayout layout{};
    layout.offset = 0;
    layout.bytesPerRow = padded;
    layout.rowsPerImage = h;

    wgpu::Extent3D extent{w, h, d};
    queue.WriteTexture(&dst, scratch.data(), scratch.size(), &layout, &extent);
}

size_t SamplerCache::KeyHash::operator()(const SamplerDesc& d) const noexcept {
    size_t h = static_cast<size_t>(d.minFilter);
    auto mix = [&h](size_t v) { h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2); };
    mix(static_cast<size_t>(d.magFilter));
    mix(static_cast<size_t>(d.mipFilter));
    mix(static_cast<size_t>(d.wrapU));
    mix(static_cast<size_t>(d.wrapV));
    mix(static_cast<size_t>(d.wrapW));
    mix(static_cast<size_t>(d.compare));
    mix(static_cast<size_t>(d.maxAnisotropy));
    return h;
}

wgpu::Sampler SamplerCache::get(const wgpu::Device& device, const SamplerDesc& desc) {
    auto it = cache_.find(desc);
    if (it != cache_.end()) return it->second;

    wgpu::SamplerDescriptor sd{};
    sd.minFilter = desc.minFilter;
    sd.magFilter = desc.magFilter;
    sd.mipmapFilter = desc.mipFilter;
    sd.addressModeU = desc.wrapU;
    sd.addressModeV = desc.wrapV;
    sd.addressModeW = desc.wrapW;
    sd.compare = desc.compare;
    sd.maxAnisotropy = desc.maxAnisotropy;
    wgpu::Sampler s = device.CreateSampler(&sd);
    cache_.emplace(desc, s);
    return s;
}

void Framebuffer::setColorAttachment(uint32_t slot, wgpu::TextureView view, wgpu::TextureFormat format,
                                     wgpu::TextureView resolveTarget) {
    assert(slot < kMaxColorAttachments);
    colorViews_[slot] = std::move(view);
    colorFormats_[slot] = format;
    resolveViews_[slot] = std::move(resolveTarget);
    if (slot + 1 > colorCount_) colorCount_ = slot + 1;
}

void Framebuffer::setDepthAttachment(wgpu::TextureView view, wgpu::TextureFormat format) {
    depthView_ = std::move(view);
    depthFormat_ = format;
}

wgpu::RenderPassEncoder Framebuffer::beginRenderPass(
    const wgpu::CommandEncoder& encoder,
    const std::array<wgpu::Color, kMaxColorAttachments>& clearColors,
    uint32_t clearColorMask,
    bool clearDepth,
    float depthClearValue,
    const char* label) const {
    std::array<wgpu::RenderPassColorAttachment, kMaxColorAttachments> attachments{};
    for (uint32_t i = 0; i < colorCount_; ++i) {
        auto& att = attachments[i];
        att.view = colorViews_[i];
        att.resolveTarget = resolveViews_[i];
        att.loadOp = ((clearColorMask >> i) & 1u) ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
        att.storeOp = wgpu::StoreOp::Store;
        att.clearValue = clearColors[i];
    }

    wgpu::RenderPassDepthStencilAttachment depthAtt{};
    if (depthView_) {
        depthAtt.view = depthView_;
        depthAtt.depthLoadOp = clearDepth ? wgpu::LoadOp::Clear : wgpu::LoadOp::Load;
        depthAtt.depthStoreOp = wgpu::StoreOp::Store;
        depthAtt.depthClearValue = depthClearValue;
    }

    wgpu::RenderPassDescriptor rpd{};
    rpd.colorAttachmentCount = colorCount_;
    rpd.colorAttachments = colorCount_ ? attachments.data() : nullptr;
    rpd.depthStencilAttachment = depthView_ ? &depthAtt : nullptr;
    if (label) rpd.label = label;

    return encoder.BeginRenderPass(&rpd);
}

PingPongPair PingPongPair::create(const wgpu::Device& device, uint32_t width, uint32_t height,
                                  GlFormat format, const char* label) {
    PingPongPair pp;
    for (uint32_t i = 0; i < 2; ++i) {
        TextureDesc td{};
        td.width = width;
        td.height = height;
        td.format = format;
        td.renderAttachment = true;
        td.sampled = true;
        td.copySrc = true;
        td.copyDst = true;
        td.label = label;
        pp.tex_[i] = Texture::create(device, td);
        pp.fbo_[i].setSize(width, height);
        pp.fbo_[i].setColorAttachment(0, pp.tex_[i].defaultView(), pp.tex_[i].format());
    }
    return pp;
}

}  // namespace gfx_wgpu

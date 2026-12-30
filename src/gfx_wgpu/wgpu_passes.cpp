#include "wgpu_passes.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>

namespace gfx_wgpu {

namespace {

constexpr const char* kBlitWgsl = R"(
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0)
    );
    var out: VsOut;
    let p = pos[idx];
    out.pos = vec4<f32>(p, 0.0, 1.0);
    // Flip V so WebGPU texture top-left matches NDC bottom-left fullscreen blit.
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@group(0) @binding(0) var uTex: texture_2d<f32>;
@group(0) @binding(1) var uSamp: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(uTex, uSamp, in.uv);
}
)";

wgpu::ShaderModule makeBlitModule(const wgpu::Device& device, const char* label) {
    wgpu::ShaderSourceWGSL src{};
    src.code = kBlitWgsl;
    wgpu::ShaderModuleDescriptor sd{};
    sd.nextInChain = &src;
    sd.label = label;
    return device.CreateShaderModule(&sd);
}

wgpu::BindGroupLayout makeBlitBGL(const wgpu::Device& device) {
    std::array<wgpu::BindGroupLayoutEntry, 2> entries{};
    entries[0].binding = 0;
    entries[0].visibility = wgpu::ShaderStage::Fragment;
    entries[0].texture.sampleType = wgpu::TextureSampleType::Float;
    entries[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    entries[1].binding = 1;
    entries[1].visibility = wgpu::ShaderStage::Fragment;
    entries[1].sampler.type = wgpu::SamplerBindingType::Filtering;

    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = entries.size();
    bgld.entries = entries.data();
    return device.CreateBindGroupLayout(&bgld);
}

wgpu::RenderPipeline makeBlitPipeline(const wgpu::Device& device, const wgpu::PipelineLayout& layout,
                                      const wgpu::ShaderModule& mod, wgpu::TextureFormat fmt) {
    wgpu::ColorTargetState target{};
    target.format = fmt;
    target.writeMask = wgpu::ColorWriteMask::All;

    wgpu::FragmentState frag{};
    frag.module = mod;
    frag.entryPoint = "fs_main";
    frag.targetCount = 1;
    frag.targets = &target;

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = layout;
    rpd.vertex.module = mod;
    rpd.vertex.entryPoint = "vs_main";
    rpd.fragment = &frag;
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    return device.CreateRenderPipeline(&rpd);
}

}  // namespace

void MipmapGenerator::init(const wgpu::Device& device) {
    shader_ = makeBlitModule(device, "ff6hd_mipmap_wgsl");
    bgl_ = makeBlitBGL(device);

    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl_;
    layout_ = device.CreatePipelineLayout(&pld);

    wgpu::SamplerDescriptor sd{};
    sd.minFilter = wgpu::FilterMode::Linear;
    sd.magFilter = wgpu::FilterMode::Linear;
    sd.mipmapFilter = wgpu::MipmapFilterMode::Nearest;
    sd.addressModeU = wgpu::AddressMode::ClampToEdge;
    sd.addressModeV = wgpu::AddressMode::ClampToEdge;
    linearSampler_ = device.CreateSampler(&sd);
}

wgpu::RenderPipeline MipmapGenerator::getPipeline(const wgpu::Device& device, wgpu::TextureFormat fmt) {
    const uint32_t key = static_cast<uint32_t>(fmt);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    auto pipe = makeBlitPipeline(device, layout_, shader_, fmt);
    pipelines_.emplace(key, pipe);
    return pipe;
}

void MipmapGenerator::generate(const wgpu::Device& device, const wgpu::CommandEncoder& encoder,
                               const Texture& tex) {
    if (tex.mipLevels() <= 1) return;
    wgpu::RenderPipeline pipe = getPipeline(device, tex.format());
    const uint32_t layers = tex.depthOrLayers();

    for (uint32_t layer = 0; layer < layers; ++layer) {
        for (uint32_t mip = 1; mip < tex.mipLevels(); ++mip) {
            wgpu::TextureView srcView = tex.createLayerView(mip - 1, layer, 1, 1);
            wgpu::TextureView dstView = tex.createLayerView(mip, layer, 1, 1);

            std::array<wgpu::BindGroupEntry, 2> bgEntries{};
            bgEntries[0].binding = 0;
            bgEntries[0].textureView = srcView;
            bgEntries[1].binding = 1;
            bgEntries[1].sampler = linearSampler_;

            wgpu::BindGroupDescriptor bgd{};
            bgd.layout = bgl_;
            bgd.entryCount = bgEntries.size();
            bgd.entries = bgEntries.data();
            wgpu::BindGroup bg = device.CreateBindGroup(&bgd);

            wgpu::RenderPassColorAttachment att{};
            att.view = dstView;
            att.loadOp = wgpu::LoadOp::Clear;
            att.storeOp = wgpu::StoreOp::Store;
            att.clearValue = {0, 0, 0, 0};

            wgpu::RenderPassDescriptor rpd{};
            rpd.colorAttachmentCount = 1;
            rpd.colorAttachments = &att;

            wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rpd);
            pass.SetPipeline(pipe);
            pass.SetBindGroup(0, bg);
            pass.Draw(3);
            pass.End();
        }
    }
}

void BlitHelper::init(const wgpu::Device& device) {
    shader_ = makeBlitModule(device, "ff6hd_blit_wgsl");
    bgl_ = makeBlitBGL(device);

    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl_;
    layout_ = device.CreatePipelineLayout(&pld);

    wgpu::SamplerDescriptor sd{};
    sd.minFilter = wgpu::FilterMode::Linear;
    sd.magFilter = wgpu::FilterMode::Linear;
    sd.addressModeU = wgpu::AddressMode::ClampToEdge;
    sd.addressModeV = wgpu::AddressMode::ClampToEdge;
    linearSampler_ = device.CreateSampler(&sd);

    sd.minFilter = wgpu::FilterMode::Nearest;
    sd.magFilter = wgpu::FilterMode::Nearest;
    nearestSampler_ = device.CreateSampler(&sd);
}

wgpu::RenderPipeline BlitHelper::getPipeline(const wgpu::Device& device, wgpu::TextureFormat fmt) {
    const uint32_t key = static_cast<uint32_t>(fmt);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) return it->second;
    auto pipe = makeBlitPipeline(device, layout_, shader_, fmt);
    pipelines_.emplace(key, pipe);
    return pipe;
}

void BlitHelper::blit(const wgpu::Device& device, const wgpu::CommandEncoder& encoder,
                      const wgpu::TextureView& srcView, const wgpu::TextureView& dstView,
                      wgpu::TextureFormat dstFormat, bool linearFilter) {
    wgpu::RenderPipeline pipe = getPipeline(device, dstFormat);

    std::array<wgpu::BindGroupEntry, 2> bgEntries{};
    bgEntries[0].binding = 0;
    bgEntries[0].textureView = srcView;
    bgEntries[1].binding = 1;
    bgEntries[1].sampler = linearFilter ? linearSampler_ : nearestSampler_;

    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = bgl_;
    bgd.entryCount = bgEntries.size();
    bgd.entries = bgEntries.data();
    wgpu::BindGroup bg = device.CreateBindGroup(&bgd);

    wgpu::RenderPassColorAttachment att{};
    att.view = dstView;
    att.loadOp = wgpu::LoadOp::Clear;
    att.storeOp = wgpu::StoreOp::Store;
    att.clearValue = {0, 0, 0, 0};

    wgpu::RenderPassDescriptor rpd{};
    rpd.colorAttachmentCount = 1;
    rpd.colorAttachments = &att;

    wgpu::RenderPassEncoder pass = encoder.BeginRenderPass(&rpd);
    pass.SetPipeline(pipe);
    pass.SetBindGroup(0, bg);
    pass.Draw(3);
    pass.End();
}

void ReadbackPool::readTexture2D(const wgpu::Device& device, const wgpu::Queue& queue,
                                 wgpu::CommandEncoder& encoder, const Texture& tex,
                                 uint32_t mipLevel, uint32_t layer, DataCallback cb) {
    const uint32_t w = std::max(1u, tex.width() >> mipLevel);
    const uint32_t h = std::max(1u, tex.height() >> mipLevel);
    const uint32_t bpp = tex.formatInfo().bytesPerPixel;
    const uint32_t unpadded = w * bpp;
    const uint32_t padded = Texture::alignRowPitch(unpadded);
    const uint64_t totalSize = static_cast<uint64_t>(padded) * h;

    auto staging = std::make_shared<Buffer>(Buffer::create(
        device, {totalSize, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "ff6hd_tex_readback"}));

    wgpu::TexelCopyTextureInfo src{};
    src.texture = tex.handle();
    src.mipLevel = mipLevel;
    src.origin = {0, 0, layer};
    src.aspect = wgpu::TextureAspect::All;

    wgpu::TexelCopyBufferInfo dst{};
    dst.buffer = staging->handle();
    dst.layout.offset = 0;
    dst.layout.bytesPerRow = padded;
    dst.layout.rowsPerImage = h;

    wgpu::Extent3D extent{w, h, 1};
    encoder.CopyTextureToBuffer(&src, &dst, &extent);

    wgpu::CommandBuffer cmd = encoder.Finish(nullptr);
    queue.Submit(1, &cmd);

    struct TexReadbackState {
        Buffer staging;
        uint32_t h = 0;
        uint32_t unpadded = 0;
        uint32_t padded = 0;
        DataCallback cb;
    };
    auto* st = new TexReadbackState{std::move(*staging), h, unpadded, padded, std::move(cb)};

    st->staging.handle().MapAsync(
        wgpu::MapMode::Read, 0, static_cast<size_t>(totalSize), wgpu::CallbackMode::AllowSpontaneous,
        [](wgpu::MapAsyncStatus status, wgpu::StringView msg, TexReadbackState* s) {
            std::unique_ptr<TexReadbackState> guard(s);
            if (status != wgpu::MapAsyncStatus::Success) {
                std::fprintf(stderr, "[readback] MapAsync failed status=%u msg=%.*s\n",
                             static_cast<unsigned>(status), static_cast<int>(msg.length),
                             msg.data ? msg.data : "");
                guard->cb(false, {});
                return;
            }
            const auto* mapped = static_cast<const uint8_t*>(
                guard->staging.handle().GetConstMappedRange(0, static_cast<size_t>(guard->padded) * guard->h));
            std::vector<uint8_t> out(static_cast<size_t>(guard->unpadded) * guard->h);
            if (mapped) {
                for (uint32_t y = 0; y < guard->h; ++y) {
                    std::memcpy(out.data() + static_cast<size_t>(y) * guard->unpadded,
                                mapped + static_cast<size_t>(y) * guard->padded, guard->unpadded);
                }
            }
            guard->staging.handle().Unmap();
            guard->cb(mapped != nullptr, out);
        },
        st);
}

void ReadbackPool::readBuffer(const wgpu::Device& device, const wgpu::Queue& queue,
                              wgpu::CommandEncoder& encoder, const Buffer& buf,
                              uint64_t offset, uint64_t size, DataCallback cb) {
    const uint64_t alignedSize = ((size + 3ULL) / 4ULL) * 4ULL;
    Buffer staging = Buffer::create(
        device, {alignedSize, wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::MapRead, "ff6hd_buf_readback"});

    encoder.CopyBufferToBuffer(buf.handle(), offset, staging.handle(), 0, alignedSize);
    wgpu::CommandBuffer cmd = encoder.Finish(nullptr);
    queue.Submit(1, &cmd);

    struct BufReadbackState {
        Buffer staging;
        uint64_t size = 0;
        uint64_t alignedSize = 0;
        DataCallback cb;
    };
    auto* st = new BufReadbackState{std::move(staging), size, alignedSize, std::move(cb)};

    st->staging.handle().MapAsync(
        wgpu::MapMode::Read, 0, static_cast<size_t>(alignedSize), wgpu::CallbackMode::AllowSpontaneous,
        [](wgpu::MapAsyncStatus status, wgpu::StringView, BufReadbackState* s) {
            std::unique_ptr<BufReadbackState> guard(s);
            if (status != wgpu::MapAsyncStatus::Success) {
                guard->cb(false, {});
                return;
            }
            const auto* mapped = static_cast<const uint8_t*>(
                guard->staging.handle().GetConstMappedRange(0, static_cast<size_t>(guard->alignedSize)));
            std::vector<uint8_t> out(static_cast<size_t>(guard->size));
            if (mapped) {
                std::memcpy(out.data(), mapped, static_cast<size_t>(guard->size));
            }
            guard->staging.handle().Unmap();
            guard->cb(mapped != nullptr, out);
        },
        st);
}

namespace MultiDrawHelper {

void drawArraysIndirectLoop(const wgpu::RenderPassEncoder& pass, const Buffer& indirectBuf,
                            uint32_t drawCount, uint64_t stride, uint64_t baseOffset) {
    for (uint32_t i = 0; i < drawCount; ++i) {
        pass.DrawIndirect(indirectBuf.handle(), baseOffset + static_cast<uint64_t>(i) * stride);
    }
}

void drawElementsIndirectLoop(const wgpu::RenderPassEncoder& pass, const Buffer& indirectBuf,
                              uint32_t drawCount, uint64_t stride, uint64_t baseOffset) {
    for (uint32_t i = 0; i < drawCount; ++i) {
        pass.DrawIndexedIndirect(indirectBuf.handle(), baseOffset + static_cast<uint64_t>(i) * stride);
    }
}

}  // namespace MultiDrawHelper

}  // namespace gfx_wgpu

#include "flat2d_renderer.hpp"

#include <algorithm>
#include <array>
#include <cstdio>

namespace render {

namespace {

struct alignas(16) Flat2DUniforms {
    float outW;
    float outH;
    float sharpness;
    float _pad;
};

struct alignas(16) AaNativeUniforms {
    uint32_t base0;
    uint32_t base1;
    int32_t kind;
    uint32_t _pad;
};

wgpu::ShaderModule compileWgsl(const wgpu::Device& device, const char* code, const char* label) {
    if (!code || code[0] == '\0') return {};
    wgpu::ShaderSourceWGSL src{};
    src.code = code;
    wgpu::ShaderModuleDescriptor sd{};
    sd.nextInChain = &src;
    sd.label = label;
    return device.CreateShaderModule(&sd);
}

}  // namespace

bool Flat2DRenderer::init(const wgpu::Device& device,
                          const char* fullscreenVertWgsl,
                          const char* flat2dFragWgsl,
                          const char* aaNativeCompWgsl,
                          wgpu::TextureFormat targetFormat) {
    vertMod_ = compileWgsl(device, fullscreenVertWgsl, "common_fullscreen.vert");
    fragMod_ = compileWgsl(device, flat2dFragWgsl, "flat2d.frag");
    aaCompMod_ = compileWgsl(device, aaNativeCompWgsl, "aa_native.comp");
    if (!vertMod_ || !fragMod_ || !aaCompMod_) {
        std::fprintf(stderr, "[render] Failed to compile Flat2DRenderer WGSL modules\n");
        return false;
    }

    wgpu::SamplerDescriptor sd{};
    sd.minFilter = wgpu::FilterMode::Linear;
    sd.magFilter = wgpu::FilterMode::Linear;
    sd.addressModeU = wgpu::AddressMode::ClampToEdge;
    sd.addressModeV = wgpu::AddressMode::ClampToEdge;
    linearSampler_ = device.CreateSampler(&sd);

    flatUbo_ = gfx_wgpu::Buffer::create(
        device, {32u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "flat2d_ubo"});
    aaUbo_ = gfx_wgpu::Buffer::create(
        device, {32u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "aa_native_ubo"});

    // 16x16xN RGBA16Float storage 2D array matching aa/native.comp.
    // Respect adapter maxTextureArrayLayers (256 on SwiftShader, up to 1024 on hardware GPUs).
    wgpu::Limits devLimits{};
    device.GetLimits(&devLimits);
    const uint32_t aaLayers = std::min<uint32_t>(1024u, std::max<uint32_t>(1u, devLimits.maxTextureArrayLayers));

    aaOutTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = 16u,
                    .height = 16u,
                    .depthOrLayers = aaLayers,
                    .mipLevels = 1u,
                    .sampleCount = 1u,
                    .dimension = wgpu::TextureDimension::e2D,
                    .format = gfx_wgpu::GlFormat::RGBA16F,
                    .storage = true,
                    .renderAttachment = false,
                    .sampled = true,
                    .copySrc = true,
                    .copyDst = false,
                    .label = "aaOut",
                });

    wgpu::TextureViewDescriptor avd{};
    avd.format = wgpu::TextureFormat::RGBA16Float;
    avd.dimension = wgpu::TextureViewDimension::e2DArray;
    avd.baseMipLevel = 0;
    avd.mipLevelCount = 1;
    avd.baseArrayLayer = 0;
    avd.arrayLayerCount = aaLayers;
    aaOutArrayView_ = aaOutTex_.handle().CreateView(&avd);

    // Render pipeline layout: group(0) empty (vert), group(1) flat2d.frag bindings.
    wgpu::BindGroupLayoutDescriptor emptyBgld{};
    emptyBgld.entryCount = 0;
    emptyBgld.entries = nullptr;
    emptyBgl0_ = device.CreateBindGroupLayout(&emptyBgld);

    wgpu::BindGroupDescriptor emptyBgd{};
    emptyBgd.layout = emptyBgl0_;
    emptyBgd.entryCount = 0;
    emptyBgd.entries = nullptr;
    emptyBg0_ = device.CreateBindGroup(&emptyBgd);

    std::array<wgpu::BindGroupLayoutEntry, 3> fE{};
    fE[0].binding = 0;
    fE[0].visibility = wgpu::ShaderStage::Fragment;
    fE[0].texture.sampleType = wgpu::TextureSampleType::Float;
    fE[0].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    fE[1].binding = 1;
    fE[1].visibility = wgpu::ShaderStage::Fragment;
    fE[1].sampler.type = wgpu::SamplerBindingType::Filtering;
    fE[2].binding = 2;
    fE[2].visibility = wgpu::ShaderStage::Fragment;
    fE[2].buffer.type = wgpu::BufferBindingType::Uniform;

    wgpu::BindGroupLayoutDescriptor fBgld{};
    fBgld.entryCount = fE.size();
    fBgld.entries = fE.data();
    fragBgl1_ = device.CreateBindGroupLayout(&fBgld);

    std::array<wgpu::BindGroupLayout, 2> rBgls = {emptyBgl0_, fragBgl1_};
    wgpu::PipelineLayoutDescriptor rPld{};
    rPld.bindGroupLayoutCount = rBgls.size();
    rPld.bindGroupLayouts = rBgls.data();
    renderLayout_ = device.CreatePipelineLayout(&rPld);

    getOrCreateRenderPipeline(device, targetFormat);

    // Compute pipeline layout for aa/native.comp (@group(0) bindings 0..5).
    std::array<wgpu::BindGroupLayoutEntry, 6> aE{};
    for (uint32_t i = 0; i < 4u; ++i) {
        aE[i].binding = i;
        aE[i].visibility = wgpu::ShaderStage::Compute;
        aE[i].texture.sampleType = wgpu::TextureSampleType::Uint;
        aE[i].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    }
    aE[4].binding = 4;
    aE[4].visibility = wgpu::ShaderStage::Compute;
    aE[4].storageTexture.access = wgpu::StorageTextureAccess::WriteOnly;
    aE[4].storageTexture.format = wgpu::TextureFormat::RGBA16Float;
    aE[4].storageTexture.viewDimension = wgpu::TextureViewDimension::e2DArray;
    aE[5].binding = 5;
    aE[5].visibility = wgpu::ShaderStage::Compute;
    aE[5].buffer.type = wgpu::BufferBindingType::Uniform;

    wgpu::BindGroupLayoutDescriptor aBgld{};
    aBgld.entryCount = aE.size();
    aBgld.entries = aE.data();
    aaBgl0_ = device.CreateBindGroupLayout(&aBgld);

    wgpu::PipelineLayoutDescriptor aPld{};
    aPld.bindGroupLayoutCount = 1;
    aPld.bindGroupLayouts = &aaBgl0_;
    wgpu::PipelineLayout aaLayout = device.CreatePipelineLayout(&aPld);

    wgpu::ComputePipelineDescriptor cpd{};
    cpd.layout = aaLayout;
    cpd.compute.module = aaCompMod_;
    cpd.compute.entryPoint = "main";
    aaPipe_ = device.CreateComputePipeline(&cpd);
    ++pipeCreateCount_;

    return !renderPipes_.empty() && static_cast<bool>(aaPipe_);
}

wgpu::RenderPipeline Flat2DRenderer::getOrCreateRenderPipeline(const wgpu::Device& device,
                                                               wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = renderPipes_.find(key);
    if (it != renderPipes_.end()) {
        return it->second;
    }

    wgpu::ColorTargetState target{};
    target.format = targetFormat;
    wgpu::FragmentState fs{};
    fs.module = fragMod_;
    fs.entryPoint = "main";
    fs.targetCount = 1;
    fs.targets = &target;

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = renderLayout_;
    rpd.vertex.module = vertMod_;
    rpd.vertex.entryPoint = "main";
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;

    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    ++pipeCreateCount_;
    renderPipes_[key] = pipe;
    return pipe;
}

void Flat2DRenderer::dispatchAaNative(const wgpu::Device& device, const wgpu::Queue& queue,
                                      const wgpu::CommandEncoder& encoder,
                                      const SnesGpuState& snesGpu,
                                      uint32_t aaKind, uint32_t base0, uint32_t base1,
                                      uint32_t sliceCount) const {
    if (!aaPipe_ || sliceCount == 0u) return;

    AaNativeUniforms u{base0, base1, static_cast<int32_t>(aaKind), 0u};
    aaUbo_.upload(queue, &u, sizeof(u));

    const WGPUTexture snesKey = snesGpu.snesMemory().handle().Get();
    if (!aaBg0_ || cachedAaKey_ != snesKey) {
        std::array<wgpu::BindGroupEntry, 6> e{};
        e[0].binding = 0;
        e[0].textureView = snesGpu.snesMemory().defaultView();
        e[1].binding = 1;
        e[1].textureView = snesGpu.cgram().defaultView();
        e[2].binding = 2;
        e[2].textureView = snesGpu.oam().defaultView();
        e[3].binding = 3;
        e[3].textureView = snesGpu.oamHi().defaultView();
        e[4].binding = 4;
        e[4].textureView = aaOutArrayView_;
        e[5].binding = 5;
        e[5].buffer = aaUbo_.handle();
        e[5].size = 32u;

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = aaBgl0_;
        bgd.entryCount = e.size();
        bgd.entries = e.data();
        aaBg0_ = device.CreateBindGroup(&bgd);
        cachedAaKey_ = snesKey;
        ++bgCreateCount_;
    }

    auto cpass = encoder.BeginComputePass();
    cpass.SetPipeline(aaPipe_);
    cpass.SetBindGroup(0, aaBg0_);
    cpass.DispatchWorkgroups(2u, 2u, sliceCount);
    cpass.End();
}

void Flat2DRenderer::renderToTarget(const wgpu::Device& device, const wgpu::Queue& queue,
                                    const wgpu::CommandEncoder& encoder,
                                    const SnesGpuState& snesGpu,
                                    const wgpu::TextureView& targetView,
                                    wgpu::TextureFormat targetFormat,
                                    uint32_t outW, uint32_t outH,
                                    float sharpness) {
    wgpu::RenderPipeline pipe = getOrCreateRenderPipeline(device, targetFormat);
    if (!pipe) return;

    Flat2DUniforms u{static_cast<float>(outW), static_cast<float>(outH), sharpness, 0.0f};
    flatUbo_.upload(queue, &u, sizeof(u));

    const WGPUTexture compKey = snesGpu.composite().handle().Get();
    if (!flatBg1_ || cachedFlatKey_ != compKey) {
        std::array<wgpu::BindGroupEntry, 3> e{};
        e[0].binding = 0;
        e[0].textureView = snesGpu.composite().defaultView();
        e[1].binding = 1;
        e[1].sampler = linearSampler_;
        e[2].binding = 2;
        e[2].buffer = flatUbo_.handle();
        e[2].size = 32u;

        wgpu::BindGroupDescriptor bgd{};
        bgd.layout = fragBgl1_;
        bgd.entryCount = e.size();
        bgd.entries = e.data();
        flatBg1_ = device.CreateBindGroup(&bgd);
        cachedFlatKey_ = compKey;
        ++bgCreateCount_;
    }
    wgpu::BindGroup& bg1 = flatBg1_;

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
    pass.SetBindGroup(0, emptyBg0_);
    pass.SetBindGroup(1, bg1);
    pass.Draw(3u);
    pass.End();
}

}  // namespace render

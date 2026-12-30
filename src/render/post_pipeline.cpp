#include "post_pipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace render {

namespace {

constexpr uint32_t kUboStride = 256u;

// WebGPU top-down fullscreen triangle vertex shader (vUv.y = 0 at top, 1 at bottom).
constexpr const char* kTexFullscreenVertWgsl = R"(
struct VsOut {
    @location(0) uv: vec2<f32>,
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var o: VsOut;
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
)";

template <size_t N>
inline void putF32(std::array<uint8_t, N>& buf, size_t off, float v) {
    std::memcpy(buf.data() + off, &v, 4);
}
template <size_t N>
inline void putI32(std::array<uint8_t, N>& buf, size_t off, int32_t v) {
    std::memcpy(buf.data() + off, &v, 4);
}
template <size_t N>
inline void putVec2(std::array<uint8_t, N>& buf, size_t off, float x, float y) {
    putF32(buf, off + 0, x);
    putF32(buf, off + 4, y);
}
template <size_t N>
inline void putVec3(std::array<uint8_t, N>& buf, size_t off, float x, float y, float z) {
    putF32(buf, off + 0, x);
    putF32(buf, off + 4, y);
    putF32(buf, off + 8, z);
}

wgpu::ShaderModule compileWgsl(const wgpu::Device& device, const char* code, const char* label) {
    if (!code || code[0] == '\0') return nullptr;
    wgpu::ShaderSourceWGSL src{};
    src.code = code;
    wgpu::ShaderModuleDescriptor sd{};
    sd.nextInChain = &src;
    sd.label = label;
    return device.CreateShaderModule(&sd);
}

inline void setTexEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                        wgpu::ShaderStage vis, wgpu::TextureSampleType sampleType,
                        wgpu::TextureViewDimension dim = wgpu::TextureViewDimension::e2D) {
    e.binding = binding;
    e.visibility = vis;
    e.texture.sampleType = sampleType;
    e.texture.viewDimension = dim;
}

inline void setSampEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                         wgpu::ShaderStage vis, wgpu::SamplerBindingType type) {
    e.binding = binding;
    e.visibility = vis;
    e.sampler.type = type;
}

inline void setBufEntry(wgpu::BindGroupLayoutEntry& e, uint32_t binding,
                        wgpu::ShaderStage vis, wgpu::BufferBindingType type) {
    e.binding = binding;
    e.visibility = vis;
    e.buffer.type = type;
}

}  // namespace

bool PostPipeline::init(const wgpu::Device& device,
                        const char* bloomDownWgsl,
                        const char* bloomUpWgsl,
                        const char* finalWgsl,
                        uint32_t renderW,
                        uint32_t renderH,
                        wgpu::TextureFormat targetFormat) {
    ready_ = false;
    renderW_ = std::max(8u, renderW);
    renderH_ = std::max(8u, renderH);
    w0_ = std::max(1u, renderW_ / 2u); h0_ = std::max(1u, renderH_ / 2u);
    w1_ = std::max(1u, w0_ / 2u);      h1_ = std::max(1u, h0_ / 2u);
    w2_ = std::max(1u, w1_ / 2u);      h2_ = std::max(1u, h1_ / 2u);

    auto makeRt = [&](uint32_t w, uint32_t h, const char* label) {
        return gfx_wgpu::Texture::create(
            device, gfx_wgpu::TextureDesc{.width = w, .height = h,
                                          .format = gfx_wgpu::GlFormat::RGBA16F,
                                          .renderAttachment = true, .sampled = true,
                                          .copySrc = false, .copyDst = false, .label = label});
    };
    bloom0_   = makeRt(w0_, h0_, "post_bloom0");
    bloom1_   = makeRt(w1_, h1_, "post_bloom1");
    bloom2_   = makeRt(w2_, h2_, "post_bloom2");
    bloomUp1_ = makeRt(w1_, h1_, "post_bloom_up1");
    bloomUp0_ = makeRt(w0_, h0_, "post_bloom_up0");

    dummyBlack_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 1u, .height = 1u,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "post_dummy_black"});

    lutIdentity_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 16u, .height = 16u, .depthOrLayers = 16u,
                                      .dimension = wgpu::TextureDimension::e3D,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "post_lut_identity"});
    lutCinema_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 16u, .height = 16u, .depthOrLayers = 16u,
                                      .dimension = wgpu::TextureDimension::e3D,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "post_lut_cinema"});

    wgpu::Queue q = device.GetQueue();
    const uint8_t black[4] = {0, 0, 0, 255};
    dummyBlack_.upload2D(q, black, 4u, 0, 0);

    // Populate 16x16x16 identity & cinema grading 3D LUTs
    std::vector<uint8_t> idData(16u * 16u * 16u * 4u);
    std::vector<uint8_t> cinData(16u * 16u * 16u * 4u);
    for (uint32_t z = 0; z < 16u; ++z) {
        for (uint32_t y = 0; y < 16u; ++y) {
            for (uint32_t x = 0; x < 16u; ++x) {
                const size_t i = ((z * 16u + y) * 16u + x) * 4u;
                const float r = static_cast<float>(x) / 15.0f;
                const float g = static_cast<float>(y) / 15.0f;
                const float b = static_cast<float>(z) / 15.0f;
                idData[i + 0u] = static_cast<uint8_t>(std::lround(r * 255.0f));
                idData[i + 1u] = static_cast<uint8_t>(std::lround(g * 255.0f));
                idData[i + 2u] = static_cast<uint8_t>(std::lround(b * 255.0f));
                idData[i + 3u] = 255u;

                // Cinema grade: cool indigo shadows, warm sunlit highlights, gentle S-curve
                auto scurve = [](float v) {
                    return v * v * (3.0f - 2.0f * v);
                };
                const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                const float hi = std::clamp((lum - 0.45f) * 1.8f, 0.0f, 1.0f);
                const float lo = 1.0f - hi;
                const float cr = std::clamp(scurve(r) * (0.94f + 0.14f * hi) - 0.02f * lo + 0.05f * hi, 0.0f, 1.0f);
                const float cg = std::clamp(scurve(g) * (0.96f + 0.08f * hi) + 0.01f * hi, 0.0f, 1.0f);
                const float cb = std::clamp(scurve(b) * (1.06f - 0.10f * hi) + 0.08f * lo, 0.0f, 1.0f);
                cinData[i + 0u] = static_cast<uint8_t>(std::lround(cr * 255.0f));
                cinData[i + 1u] = static_cast<uint8_t>(std::lround(cg * 255.0f));
                cinData[i + 2u] = static_cast<uint8_t>(std::lround(cb * 255.0f));
                cinData[i + 3u] = 255u;
            }
        }
    }
    lutIdentity_.upload3D(q, idData.data(), 4u, 0);
    lutCinema_.upload3D(q, cinData.data(), 4u, 0);

    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        sd.addressModeW = wgpu::AddressMode::ClampToEdge;
        linearSampler_ = device.CreateSampler(&sd);
    }

    downUbo_  = gfx_wgpu::Buffer::create(device, {3u * kUboStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "post_down_ubo"});
    upUbo_    = gfx_wgpu::Buffer::create(device, {2u * kUboStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "post_up_ubo"});
    finalUbo_ = gfx_wgpu::Buffer::create(device, {560u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "post_final_ubo"});

    fsVertMod_ = compileWgsl(device, kTexFullscreenVertWgsl, "post_fs_vert");
    wgpu::ShaderModule downMod = compileWgsl(device, bloomDownWgsl, "post_bloom_down");
    wgpu::ShaderModule upMod   = compileWgsl(device, bloomUpWgsl, "post_bloom_up");
    finalMod_                  = compileWgsl(device, finalWgsl, "post_final");
    if (!fsVertMod_ || !downMod || !upMod || !finalMod_) {
        std::fprintf(stderr, "[post_pipeline] Missing required WGSL shader module\n");
        return false;
    }

    wgpu::BindGroupLayoutDescriptor emptyBgld{};
    emptyBgld.entryCount = 0;
    emptyBgl_ = device.CreateBindGroupLayout(&emptyBgld);
    wgpu::BindGroupDescriptor emptyBgd{};
    emptyBgd.layout = emptyBgl_;
    emptyBgd.entryCount = 0;
    emptyBg_ = device.CreateBindGroup(&emptyBgd);

    // bloom_down (@group(1) bindings 0..2)
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        downBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, downBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        wgpu::ColorTargetState target{}; target.format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{}; fs.module = downMod; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod_; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        downPipe_ = device.CreateRenderPipeline(&rpd);
        ++pipeCreateCount_;
    }

    // bloom_up (@group(1) bindings 0..4)
    {
        std::array<wgpu::BindGroupLayoutEntry, 5> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        upBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, upBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        wgpu::ColorTargetState target{}; target.format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{}; fs.module = upMod; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod_; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        upPipe_ = device.CreateRenderPipeline(&rpd);
        ++pipeCreateCount_;
    }

    // post_final (@group(1) bindings 0..18)
    {
        std::array<wgpu::BindGroupLayoutEntry, 19> e{};
        for (uint32_t i = 0; i < 7u; ++i) {
            setTexEntry(e[i * 2u], i * 2u, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float, wgpu::TextureViewDimension::e2D);
            setSampEntry(e[i * 2u + 1u], i * 2u + 1u, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        }
        // binding 14/15: 3D LUT
        setTexEntry(e[14], 14, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float, wgpu::TextureViewDimension::e3D);
        setSampEntry(e[15], 15, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        // binding 16/17: uDebugTex
        setTexEntry(e[16], 16, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float, wgpu::TextureViewDimension::e2D);
        setSampEntry(e[17], 17, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        // binding 18: FF6Uniforms (560 B)
        setBufEntry(e[18], 18, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);

        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        finalBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, finalBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        finalLayout_ = device.CreatePipelineLayout(&pld);
    }

    // Pre-create static bloom pyramid bind groups (down1, down2, up0, up1).
    auto makeDownBg = [&](uint32_t slice, const wgpu::TextureView& srcView) {
        std::array<wgpu::BindGroupEntry, 3> be{};
        be[0].binding = 0; be[0].textureView = srcView;
        be[1].binding = 1; be[1].sampler = linearSampler_;
        be[2].binding = 2; be[2].buffer = downUbo_.handle();
        be[2].offset = static_cast<uint64_t>(slice) * kUboStride;
        be[2].size = 144u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = downBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        ++bgCreateCount_;
        return device.CreateBindGroup(&bgd);
    };
    auto makeUpBg = [&](uint32_t slice, const wgpu::TextureView& lowView, const wgpu::TextureView& curView) {
        std::array<wgpu::BindGroupEntry, 5> be{};
        be[0].binding = 0; be[0].textureView = lowView;
        be[1].binding = 1; be[1].sampler = linearSampler_;
        be[2].binding = 2; be[2].textureView = curView;
        be[3].binding = 3; be[3].sampler = linearSampler_;
        be[4].binding = 4; be[4].buffer = upUbo_.handle();
        be[4].offset = static_cast<uint64_t>(slice) * kUboStride;
        be[4].size = 32u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = upBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        ++bgCreateCount_;
        return device.CreateBindGroup(&bgd);
    };
    downBg1_ = makeDownBg(1u, bloom0_.defaultView());
    downBg2_ = makeDownBg(2u, bloom1_.defaultView());
    upBg0_   = makeUpBg(0u, bloom2_.defaultView(), bloom1_.defaultView());
    upBg1_   = makeUpBg(1u, bloomUp1_.defaultView(), bloom0_.defaultView());

    wgpu::RenderPipeline pipe = getOrCreateFinalPipeline(device, targetFormat);
    ready_ = (downPipe_ && upPipe_ && pipe);
    return ready_;
}

wgpu::RenderPipeline PostPipeline::getOrCreateFinalPipeline(const wgpu::Device& device,
                                                            wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = finalPipes_.find(key);
    if (it != finalPipes_.end()) return it->second;

    wgpu::ColorTargetState target{};
    target.format = targetFormat;
    wgpu::FragmentState fs{};
    fs.module = finalMod_; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = finalLayout_;
    rpd.vertex.module = fsVertMod_; rpd.vertex.entryPoint = "main";
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;
    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    ++pipeCreateCount_;
    finalPipes_[key] = pipe;
    return pipe;
}

void PostPipeline::render(const wgpu::Device& device,
                          const wgpu::Queue& queue,
                          const wgpu::CommandEncoder& encoder,
                          const wgpu::TextureView& hdrView,
                          const wgpu::TextureView& targetView,
                          wgpu::TextureFormat targetFormat,
                          const PostParams& params) {
    if (!ready_) return;

    if (!downBg0_ || cachedDown0View_ != hdrView.Get()) {
        std::array<wgpu::BindGroupEntry, 3> be{};
        be[0].binding = 0; be[0].textureView = hdrView;
        be[1].binding = 1; be[1].sampler = linearSampler_;
        be[2].binding = 2; be[2].buffer = downUbo_.handle(); be[2].offset = 0u; be[2].size = 144u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = downBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        downBg0_ = device.CreateBindGroup(&bgd);
        cachedDown0View_ = hdrView.Get();
        ++bgCreateCount_;
    }

    auto runDown = [&](uint32_t slice, uint32_t srcW, uint32_t srcH,
                       const wgpu::TextureView& dstView, uint32_t dstW, uint32_t dstH,
                       float threshold, float knee, const wgpu::BindGroup& bg) {
        std::array<uint8_t, 144> u{};
        putVec2(u, 104, 1.0f / static_cast<float>(srcW), 1.0f / static_cast<float>(srcH));
        putVec2(u, 112, 1.0f / static_cast<float>(dstW), 1.0f / static_cast<float>(dstH));
        putF32(u, 120, threshold);
        putF32(u, 124, knee);
        const uint64_t off = static_cast<uint64_t>(slice) * kUboStride;
        downUbo_.upload(queue, u.data(), u.size(), off);

        wgpu::RenderPassColorAttachment ca{};
        ca.view = dstView; ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;
        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(downPipe_);
        pass.SetBindGroup(0, emptyBg_);
        pass.SetBindGroup(1, bg);
        pass.Draw(3u);
        pass.End();
    };

    auto runUp = [&](uint32_t slice, uint32_t lowW, uint32_t lowH,
                     const wgpu::TextureView& dstView, uint32_t dstW, uint32_t dstH,
                     float scatter, const wgpu::BindGroup& bg) {
        std::array<uint8_t, 32> u{};
        putVec2(u, 0, 1.0f / static_cast<float>(lowW), 1.0f / static_cast<float>(lowH));
        putVec2(u, 8, 1.0f / static_cast<float>(dstW), 1.0f / static_cast<float>(dstH));
        putF32(u, 16, scatter);
        const uint64_t off = static_cast<uint64_t>(slice) * kUboStride;
        upUbo_.upload(queue, u.data(), u.size(), off);

        wgpu::RenderPassColorAttachment ca{};
        ca.view = dstView; ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;
        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(upPipe_);
        pass.SetBindGroup(0, emptyBg_);
        pass.SetBindGroup(1, bg);
        pass.Draw(3u);
        pass.End();
    };

    // 3-level bloom downsample + 2-level tent upsample
    runDown(0u, renderW_, renderH_, bloom0_.defaultView(), w0_, h0_, params.bloomThreshold, params.bloomKnee, downBg0_);
    runDown(1u, w0_, h0_, bloom1_.defaultView(), w1_, h1_, 0.0f, 0.0f, downBg1_);
    runDown(2u, w1_, h1_, bloom2_.defaultView(), w2_, h2_, 0.0f, 0.0f, downBg2_);
    runUp(0u, w2_, h2_, bloomUp1_.defaultView(), w1_, h1_, 0.65f, upBg0_);
    runUp(1u, w1_, h1_, bloomUp0_.defaultView(), w0_, h0_, 0.65f, upBg1_);

    // Final composite pass (post_final.frag.wgsl)
    std::array<uint8_t, 560> fu{};
    putI32(fu, 100, 0); // uPpuMath
    putVec2(fu, 232, 1.0f / static_cast<float>(renderW_), 1.0f / static_cast<float>(renderH_));
    putI32(fu, 240, 0); // uFocusMask
    putI32(fu, 244, 0); // uUpscale
    putVec2(fu, 248, 1.0f / static_cast<float>(w0_), 1.0f / static_cast<float>(h0_));
    putF32(fu, 256, params.bloomStrength);
    putI32(fu, 260, 0); // uBloomMix (additive)
    putI32(fu, 264, 0); // uRoomCoverage
    putVec3(fu, 272, 0.0f, 0.0f, 0.0f);
    putF32(fu, 284, params.exposure);
    putI32(fu, 288, 0); // uWbOn
    putI32(fu, 352, 0); // uGradeOn
    putF32(fu, 464, params.lutStrength);
    putF32(fu, 468, 16.0f);
    putF32(fu, 472, params.vignette);
    putF32(fu, 476, static_cast<float>(renderW_) / static_cast<float>(renderH_));
    putVec2(fu, 480, 0.0f, 0.0f); // uCA
    putF32(fu, 488, 0.0f);        // uSharpen
    putF32(fu, 492, params.grain);
    putF32(fu, 496, params.grainSeed);
    putF32(fu, 500, params.brightness);
    putVec3(fu, 512, 0.0f, 0.0f, 0.0f);
    putI32(fu, 524, 1); // uDither
    putI32(fu, 528, 0); // uDebug
    putI32(fu, 532, 0); // uKeepOn
    finalUbo_.upload(queue, fu.data(), fu.size());

    if (!finalBgIdentity_ || !finalBgCinema_ || cachedFinalHdrView_ != hdrView.Get()) {
        auto makeFinalBg = [&](const wgpu::TextureView& lutView) {
            std::array<wgpu::BindGroupEntry, 19> be{};
            be[0].binding = 0;  be[0].textureView = dummyBlack_.defaultView();
            be[1].binding = 1;  be[1].sampler = linearSampler_;
            be[2].binding = 2;  be[2].textureView = dummyBlack_.defaultView();
            be[3].binding = 3;  be[3].sampler = linearSampler_;
            be[4].binding = 4;  be[4].textureView = dummyBlack_.defaultView();
            be[5].binding = 5;  be[5].sampler = linearSampler_;
            be[6].binding = 6;  be[6].textureView = dummyBlack_.defaultView();
            be[7].binding = 7;  be[7].sampler = linearSampler_;
            be[8].binding = 8;  be[8].textureView = hdrView;
            be[9].binding = 9;  be[9].sampler = linearSampler_;
            be[10].binding = 10; be[10].textureView = bloomUp0_.defaultView();
            be[11].binding = 11; be[11].sampler = linearSampler_;
            be[12].binding = 12; be[12].textureView = dummyBlack_.defaultView();
            be[13].binding = 13; be[13].sampler = linearSampler_;
            be[14].binding = 14; be[14].textureView = lutView;
            be[15].binding = 15; be[15].sampler = linearSampler_;
            be[16].binding = 16; be[16].textureView = dummyBlack_.defaultView();
            be[17].binding = 17; be[17].sampler = linearSampler_;
            be[18].binding = 18; be[18].buffer = finalUbo_.handle(); be[18].size = 560u;
            wgpu::BindGroupDescriptor bgd{}; bgd.layout = finalBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
            ++bgCreateCount_;
            return device.CreateBindGroup(&bgd);
        };
        finalBgIdentity_ = makeFinalBg(lutIdentity_.defaultView());
        finalBgCinema_ = makeFinalBg(lutCinema_.defaultView());
        cachedFinalHdrView_ = hdrView.Get();
    }
    const wgpu::BindGroup& bg = params.useCinemaLut ? finalBgCinema_ : finalBgIdentity_;

    wgpu::RenderPipeline pipe = getOrCreateFinalPipeline(device, targetFormat);
    wgpu::RenderPassColorAttachment ca{};
    ca.view = targetView; ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Store;
    ca.clearValue = {0.0, 0.0, 0.0, 1.0};
    wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;
    auto pass = encoder.BeginRenderPass(&rpd);
    pass.SetPipeline(pipe);
    pass.SetBindGroup(0, emptyBg_);
    pass.SetBindGroup(1, bg);
    pass.Draw(3u);
    pass.End();
}

}  // namespace render

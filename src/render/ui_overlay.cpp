#include "ui_overlay.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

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
                        wgpu::ShaderStage vis, wgpu::TextureSampleType sampleType) {
    e.binding = binding;
    e.visibility = vis;
    e.texture.sampleType = sampleType;
    e.texture.viewDimension = wgpu::TextureViewDimension::e2D;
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

uint32_t nextUtf8Codepoint(const std::string& s, size_t& i) {
    const uint8_t b0 = static_cast<uint8_t>(s[i++]);
    if ((b0 & 0x80u) == 0u) return b0;
    if ((b0 & 0xE0u) == 0xC0u && i < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[i++]);
        return ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && i + 1 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[i++]);
        const uint8_t b2 = static_cast<uint8_t>(s[i++]);
        return ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && i + 2 < s.size()) {
        const uint8_t b1 = static_cast<uint8_t>(s[i++]);
        const uint8_t b2 = static_cast<uint8_t>(s[i++]);
        const uint8_t b3 = static_cast<uint8_t>(s[i++]);
        return ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) | ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
    }
    return 0x3Fu;
}

}  // namespace

bool UiOverlayRenderer::init(const wgpu::Device& device,
                             const wgpu::Queue& queue,
                             const UiShaderSources& shaders,
                             uint32_t renderW,
                             uint32_t renderH,
                             wgpu::TextureFormat targetFormat) {
    ready_ = false;
    renderW_ = std::max(8u, renderW);
    renderH_ = std::max(8u, renderH);
    blurW_ = std::max(1u, renderW_ / 2u);
    blurH_ = std::max(1u, renderH_ / 2u);

    blurTmp_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = blurW_, .height = blurH_,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .renderAttachment = true, .sampled = true,
                                      .copySrc = false, .copyDst = false,
                                      .label = "ui_blur_tmp"});
    blurOut_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = blurW_, .height = blurH_,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .renderAttachment = true, .sampled = true,
                                      .copySrc = false, .copyDst = false,
                                      .label = "ui_blur_out"});
    dummyWhite_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 1u, .height = 1u,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "ui_dummy_white"});
    const uint8_t white[4] = {255, 255, 255, 255};
    dummyWhite_.upload2D(queue, white, 4u, 0, 0);

    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        linearClampSamp_ = device.CreateSampler(&sd);
    }

    blurUbo_     = gfx_wgpu::Buffer::create(device, {2u * kUboStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "ui_blur_ubo"});
    backdropUbo_ = gfx_wgpu::Buffer::create(device, {2u * kUboStride, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "ui_backdrop_ubo"});
    uiVertUbo_   = gfx_wgpu::Buffer::create(device, {32u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "ui_vert_ubo"});
    uiFragUbo_   = gfx_wgpu::Buffer::create(device, {16u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "ui_frag_ubo"});

    vertexCapBytes_ = 4096u * sizeof(UiVertex);
    vertexBuf_ = gfx_wgpu::Buffer::create(device, {vertexCapBytes_, wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "ui_vbo"});

    fsVertMod_   = compileWgsl(device, kTexFullscreenVertWgsl, "ui_fs_vert");
    blurMod_     = compileWgsl(device, shaders.blurFrag, "ui_blur_frag");
    backdropMod_ = compileWgsl(device, shaders.backdropFrag, "ui_backdrop_frag");
    uiVertMod_   = compileWgsl(device, shaders.uiVert, "ui_ui_vert");
    uiFragMod_   = compileWgsl(device, shaders.uiFrag, "ui_ui_frag");
    if (!fsVertMod_ || !blurMod_ || !backdropMod_ || !uiVertMod_ || !uiFragMod_) {
        std::fprintf(stderr, "[ui_overlay] Missing required WGSL shader module\n");
        return false;
    }

    wgpu::BindGroupLayoutDescriptor emptyBgld{};
    emptyBgld.entryCount = 0;
    emptyBgl_ = device.CreateBindGroupLayout(&emptyBgld);
    wgpu::BindGroupDescriptor emptyBgd{};
    emptyBgd.layout = emptyBgl_;
    emptyBgd.entryCount = 0;
    emptyBg_ = device.CreateBindGroup(&emptyBgd);

    // ui_blur (@group(1) bindings 0..2)
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        blurBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, blurBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        wgpu::ColorTargetState target{}; target.format = wgpu::TextureFormat::RGBA8Unorm;
        wgpu::FragmentState fs{}; fs.module = blurMod_; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod_; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        blurPipe_ = device.CreateRenderPipeline(&rpd);
        ++pipeCreateCount_;
    }

    // ui_backdrop (@group(1) bindings 0..2)
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        backdropBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, backdropBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        backdropLayout_ = device.CreatePipelineLayout(&pld);
    }

    // ui_ui (@group(0) binding 0 UBO, @group(1) bindings 0..6)
    {
        wgpu::BindGroupLayoutEntry e0{};
        setBufEntry(e0, 0, wgpu::ShaderStage::Vertex, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld0{}; bgld0.entryCount = 1; bgld0.entries = &e0;
        uiBgl0_ = device.CreateBindGroupLayout(&bgld0);

        std::array<wgpu::BindGroupLayoutEntry, 7> e1{};
        setTexEntry(e1[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float); // uJapaneseAtlas
        setSampEntry(e1[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e1[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float); // uAtlas
        setSampEntry(e1[3], 3, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e1[4], 4, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float); // uImage
        setSampEntry(e1[5], 5, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e1[6], 6, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld1{}; bgld1.entryCount = e1.size(); bgld1.entries = e1.data();
        uiBgl1_ = device.CreateBindGroupLayout(&bgld1);

        std::array<wgpu::BindGroupLayout, 2> bgls = {uiBgl0_, uiBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        uiLayout_ = device.CreatePipelineLayout(&pld);

        wgpu::BindGroupEntry be0{};
        be0.binding = 0; be0.buffer = uiVertUbo_.handle(); be0.size = 32u;
        wgpu::BindGroupDescriptor bgd0{}; bgd0.layout = uiBgl0_; bgd0.entryCount = 1; bgd0.entries = &be0;
        uiBg0_ = device.CreateBindGroup(&bgd0);
        ++bgCreateCount_;
    }

    // Pre-create static blurBg1_ (blurTmp -> blurOut) and backdropBg_ (blurOut -> target).
    {
        std::array<wgpu::BindGroupEntry, 3> be{};
        be[0].binding = 0; be[0].textureView = blurTmp_.defaultView();
        be[1].binding = 1; be[1].sampler = linearClampSamp_;
        be[2].binding = 2; be[2].buffer = blurUbo_.handle(); be[2].offset = kUboStride; be[2].size = 16u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = blurBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        blurBg1_ = device.CreateBindGroup(&bgd);
        ++bgCreateCount_;
    }
    {
        std::array<wgpu::BindGroupEntry, 3> bbe{};
        bbe[0].binding = 0; bbe[0].textureView = blurOut_.defaultView();
        bbe[1].binding = 1; bbe[1].sampler = linearClampSamp_;
        bbe[2].binding = 2; bbe[2].buffer = backdropUbo_.handle(); bbe[2].size = 32u;
        wgpu::BindGroupDescriptor bbgd{}; bbgd.layout = backdropBgl1_; bbgd.entryCount = bbe.size(); bbgd.entries = bbe.data();
        backdropBg_ = device.CreateBindGroup(&bbgd);
        ++bgCreateCount_;
    }

    rebuildUiBindGroup(device);
    wgpu::RenderPipeline bPipe = getOrCreateBackdropPipeline(device, targetFormat);
    wgpu::RenderPipeline uPipe = getOrCreateUiPipeline(device, targetFormat);
    ready_ = (blurPipe_ && bPipe && uPipe);
    return ready_;
}

void UiOverlayRenderer::rebuildUiBindGroup(const wgpu::Device& device) {
    wgpu::TextureView jpView = jpAtlasTex_.handle() ? jpAtlasTex_.defaultView() : dummyWhite_.defaultView();
    std::array<wgpu::BindGroupEntry, 7> be1{};
    be1[0].binding = 0; be1[0].textureView = jpView;
    be1[1].binding = 1; be1[1].sampler = linearClampSamp_;
    be1[2].binding = 2; be1[2].textureView = dummyWhite_.defaultView();
    be1[3].binding = 3; be1[3].sampler = linearClampSamp_;
    be1[4].binding = 4; be1[4].textureView = dummyWhite_.defaultView();
    be1[5].binding = 5; be1[5].sampler = linearClampSamp_;
    be1[6].binding = 6; be1[6].buffer = uiFragUbo_.handle(); be1[6].size = 16u;
    wgpu::BindGroupDescriptor bgd1{}; bgd1.layout = uiBgl1_; bgd1.entryCount = be1.size(); bgd1.entries = be1.data();
    uiBg1_ = device.CreateBindGroup(&bgd1);
    ++bgCreateCount_;
}

bool UiOverlayRenderer::uploadFontAtlas(const wgpu::Device& device,
                                        const wgpu::Queue& queue,
                                        const platform::FontAtlas& atlas) {
    if (atlas.width() == 0 || atlas.height() == 0 || atlas.rgbaPixels().empty()) return false;
    font_ = &atlas;
    jpAtlasTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = atlas.width(), .height = atlas.height(),
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "ui_overlay_jp_atlas"});
    jpAtlasTex_.upload2D(queue, atlas.rgbaPixels().data(), 4u, 0, 0);
    if (uiBgl1_) rebuildUiBindGroup(device);
    return true;
}

wgpu::RenderPipeline UiOverlayRenderer::getOrCreateBackdropPipeline(const wgpu::Device& device,
                                                                    wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = backdropPipes_.find(key);
    if (it != backdropPipes_.end()) return it->second;

    wgpu::BlendState pmaBlend{};
    pmaBlend.color.operation = wgpu::BlendOperation::Add;
    pmaBlend.color.srcFactor = wgpu::BlendFactor::One;
    pmaBlend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
    pmaBlend.alpha.operation = wgpu::BlendOperation::Add;
    pmaBlend.alpha.srcFactor = wgpu::BlendFactor::One;
    pmaBlend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;

    wgpu::ColorTargetState target{};
    target.format = targetFormat;
    target.blend = &pmaBlend;
    wgpu::FragmentState fs{}; fs.module = backdropMod_; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = backdropLayout_;
    rpd.vertex.module = fsVertMod_; rpd.vertex.entryPoint = "main";
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;
    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    ++pipeCreateCount_;
    backdropPipes_[key] = pipe;
    return pipe;
}

wgpu::RenderPipeline UiOverlayRenderer::getOrCreateUiPipeline(const wgpu::Device& device,
                                                              wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = uiPipes_.find(key);
    if (it != uiPipes_.end()) return it->second;

    std::array<wgpu::VertexAttribute, 4> attrs{};
    attrs[0].shaderLocation = 0; attrs[0].offset = 0;  attrs[0].format = wgpu::VertexFormat::Float32x2;
    attrs[1].shaderLocation = 1; attrs[1].offset = 8;  attrs[1].format = wgpu::VertexFormat::Float32x2;
    attrs[2].shaderLocation = 2; attrs[2].offset = 16; attrs[2].format = wgpu::VertexFormat::Float32x4;
    attrs[3].shaderLocation = 3; attrs[3].offset = 32; attrs[3].format = wgpu::VertexFormat::Float32x4;

    wgpu::VertexBufferLayout vbl{};
    vbl.arrayStride = sizeof(UiVertex);
    vbl.stepMode = wgpu::VertexStepMode::Vertex;
    vbl.attributeCount = attrs.size();
    vbl.attributes = attrs.data();

    wgpu::BlendState pmaBlend{};
    pmaBlend.color.operation = wgpu::BlendOperation::Add;
    pmaBlend.color.srcFactor = wgpu::BlendFactor::One;
    pmaBlend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
    pmaBlend.alpha.operation = wgpu::BlendOperation::Add;
    pmaBlend.alpha.srcFactor = wgpu::BlendFactor::One;
    pmaBlend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;

    wgpu::ColorTargetState target{};
    target.format = targetFormat;
    target.blend = &pmaBlend;
    wgpu::FragmentState fs{}; fs.module = uiFragMod_; fs.entryPoint = "main"; fs.targetCount = 1; fs.targets = &target;
    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = uiLayout_;
    rpd.vertex.module = uiVertMod_; rpd.vertex.entryPoint = "main";
    rpd.vertex.bufferCount = 1; rpd.vertex.buffers = &vbl;
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;
    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    ++pipeCreateCount_;
    uiPipes_[key] = pipe;
    return pipe;
}

void UiOverlayRenderer::beginBatch() {
    vertices_.clear();
}

void UiOverlayRenderer::addRoundedRect(float x, float y, float w, float h, float radius,
                                       float r, float g, float b, float a) {
    const float hw = w * 0.5f;
    const float hh = h * 0.5f;
    const float rad = std::min(radius, std::min(hw, hh));
    const float x0 = x, y0 = y, x1 = x + w, y1 = y + h;
    // mode=2: vUv is local offset from center in pixels; vParams=(2, halfW, halfH, radius)
    const UiVertex v0{x0, y0, -hw, -hh, r, g, b, a, 2.0f, hw, hh, rad};
    const UiVertex v1{x1, y0,  hw, -hh, r, g, b, a, 2.0f, hw, hh, rad};
    const UiVertex v2{x1, y1,  hw,  hh, r, g, b, a, 2.0f, hw, hh, rad};
    const UiVertex v3{x0, y1, -hw,  hh, r, g, b, a, 2.0f, hw, hh, rad};
    vertices_.push_back(v0); vertices_.push_back(v1); vertices_.push_back(v2);
    vertices_.push_back(v0); vertices_.push_back(v2); vertices_.push_back(v3);
}

void UiOverlayRenderer::addTextUtf8(const std::string& utf8, float x, float y, float scale,
                                    float r, float g, float b, float a) {
    if (!font_) return;
    float penX = x;
    const float baseline = y + static_cast<float>(font_->pixelHeight()) * scale;
    size_t i = 0;
    while (i < utf8.size()) {
        const uint32_t cp = nextUtf8Codepoint(utf8, i);
        if (cp == '\n') {
            penX = x;
            continue;
        }
        const auto* gm = font_->findGlyph(cp);
        if (!gm) {
            penX += static_cast<float>(font_->pixelHeight()) * 0.5f * scale;
            continue;
        }
        if (gm->w > 0 && gm->h > 0) {
            const float gx0 = penX + static_cast<float>(gm->bearingX) * scale;
            const float gy0 = baseline - static_cast<float>(gm->bearingY) * scale;
            const float gx1 = gx0 + static_cast<float>(gm->w) * scale;
            const float gy1 = gy0 + static_cast<float>(gm->h) * scale;
            const float u0 = static_cast<float>(gm->x);
            const float v0 = static_cast<float>(gm->y);
            const float u1 = u0 + static_cast<float>(gm->w);
            const float v1 = v0 + static_cast<float>(gm->h);
            // mode=5: textureLoad(uJapaneseAtlas, vec2<i32>(floor(vUv)), 0)
            const UiVertex q0{gx0, gy0, u0, v0, r, g, b, a, 5.0f, 0.0f, 0.0f, 0.0f};
            const UiVertex q1{gx1, gy0, u1, v0, r, g, b, a, 5.0f, 0.0f, 0.0f, 0.0f};
            const UiVertex q2{gx1, gy1, u1, v1, r, g, b, a, 5.0f, 0.0f, 0.0f, 0.0f};
            const UiVertex q3{gx0, gy1, u0, v1, r, g, b, a, 5.0f, 0.0f, 0.0f, 0.0f};
            vertices_.push_back(q0); vertices_.push_back(q1); vertices_.push_back(q2);
            vertices_.push_back(q0); vertices_.push_back(q2); vertices_.push_back(q3);
        }
        penX += static_cast<float>(gm->advance) * scale;
    }
}

void UiOverlayRenderer::render(const wgpu::Device& device,
                               const wgpu::Queue& queue,
                               const wgpu::CommandEncoder& encoder,
                               const wgpu::TextureView& srcView,
                               const wgpu::TextureView& targetView,
                               wgpu::TextureFormat targetFormat,
                               float blurAlpha,
                               float dimAlpha) {
    if (!ready_) return;

    if (!blurBg0_ || cachedBlur0View_ != srcView.Get()) {
        std::array<wgpu::BindGroupEntry, 3> be{};
        be[0].binding = 0; be[0].textureView = srcView;
        be[1].binding = 1; be[1].sampler = linearClampSamp_;
        be[2].binding = 2; be[2].buffer = blurUbo_.handle(); be[2].offset = 0u; be[2].size = 16u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = blurBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        blurBg0_ = device.CreateBindGroup(&bgd);
        cachedBlur0View_ = srcView.Get();
        ++bgCreateCount_;
    }

    // Passes 1-2: separable 5-tap Gaussian blur (half-res)
    auto runBlur = [&](uint32_t slice, const wgpu::TextureView& outView, float dx, float dy, const wgpu::BindGroup& bg) {
        std::array<uint8_t, 16> u{};
        putVec2(u, 0, dx, dy);
        const uint64_t off = static_cast<uint64_t>(slice) * kUboStride;
        blurUbo_.upload(queue, u.data(), u.size(), off);

        wgpu::RenderPassColorAttachment ca{};
        ca.view = outView; ca.loadOp = wgpu::LoadOp::Clear; ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;
        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(blurPipe_);
        pass.SetBindGroup(0, emptyBg_);
        pass.SetBindGroup(1, bg);
        pass.Draw(3u);
        pass.End();
    };
    runBlur(0u, blurTmp_.defaultView(), 1.5f / static_cast<float>(blurW_), 0.0f, blurBg0_);
    runBlur(1u, blurOut_.defaultView(), 0.0f, 1.5f / static_cast<float>(blurH_), blurBg1_);

    // Pass 3: Frosted backdrop + dim vignette over targetView (LoadOp::Load)
    wgpu::RenderPipeline bPipe = getOrCreateBackdropPipeline(device, targetFormat);
    wgpu::RenderPipeline uPipe = getOrCreateUiPipeline(device, targetFormat);
    const float aspect = static_cast<float>(renderW_) / static_cast<float>(renderH_);

    std::array<uint8_t, 32> bu{};
    putF32(bu, 0, std::clamp(blurAlpha, 0.0f, 1.0f));
    putF32(bu, 4, std::clamp(dimAlpha, 0.0f, 1.0f));
    putVec2(bu, 8, aspect, 1.0f);
    putVec3(bu, 16, 0.14f, 0.19f, 0.34f);
    backdropUbo_.upload(queue, bu.data(), bu.size(), 0u);

    std::array<uint8_t, 32> vu{};
    putVec2(vu, 0, static_cast<float>(renderW_), static_cast<float>(renderH_));
    putF32(vu, 8, 1.0f); // uScale
    putVec2(vu, 16, 0.0f, 0.0f);
    uiVertUbo_.upload(queue, vu.data(), vu.size());

    std::array<uint8_t, 16> fu{};
    putF32(fu, 0, 1.0f); // uScale
    uiFragUbo_.upload(queue, fu.data(), fu.size());

    if (!vertices_.empty()) {
        const uint64_t bytes = vertices_.size() * sizeof(UiVertex);
        if (bytes > vertexCapBytes_) {
            vertexCapBytes_ = bytes * 2u;
            vertexBuf_ = gfx_wgpu::Buffer::create(
                device, {vertexCapBytes_, wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "ui_vbo"});
        }
        vertexBuf_.upload(queue, vertices_.data(), bytes);
    }

    wgpu::RenderPassColorAttachment ca{};
    ca.view = targetView; ca.loadOp = wgpu::LoadOp::Load; ca.storeOp = wgpu::StoreOp::Store;
    wgpu::RenderPassDescriptor rpd{}; rpd.colorAttachmentCount = 1; rpd.colorAttachments = &ca;
    auto pass = encoder.BeginRenderPass(&rpd);
    pass.SetPipeline(bPipe);
    pass.SetBindGroup(0, emptyBg_);
    pass.SetBindGroup(1, backdropBg_);
    pass.Draw(3u);

    if (!vertices_.empty()) {
        pass.SetPipeline(uPipe);
        pass.SetBindGroup(0, uiBg0_);
        pass.SetBindGroup(1, uiBg1_);
        pass.SetVertexBuffer(0, vertexBuf_.handle(), 0u, vertices_.size() * sizeof(UiVertex));
        pass.Draw(static_cast<uint32_t>(vertices_.size()));
    }
    pass.End();
}

}  // namespace render

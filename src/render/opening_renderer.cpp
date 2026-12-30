#include "opening_renderer.hpp"

#include <zlib.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace render {

namespace {

inline uint32_t readBe32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline uint8_t paethPredictor(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a);
    const int pb = std::abs(p - b);
    const int pc = std::abs(p - c);
    if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
    if (pb <= pc) return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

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
template <size_t N>
inline void putVec4(std::array<uint8_t, N>& buf, size_t off, float x, float y, float z, float w) {
    putF32(buf, off + 0, x);
    putF32(buf, off + 4, y);
    putF32(buf, off + 8, z);
    putF32(buf, off + 12, w);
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

float hash2d(int x, int y) {
    uint32_t n = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u;
    n = (n ^ (n >> 13)) * 1274126177u;
    return static_cast<float>((n ^ (n >> 16)) & 0xFFFFu) / 65535.0f;
}

float valueNoise(float x, float y) {
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const float fx = x - std::floor(x);
    const float fy = y - std::floor(y);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float a = hash2d(ix, iy);
    const float b = hash2d(ix + 1, iy);
    const float c = hash2d(ix, iy + 1);
    const float d = hash2d(ix + 1, iy + 1);
    return (a + (b - a) * ux) + ((c - a) + (a - b - c + d) * ux) * uy;
}

float fbm2d(float x, float y) {
    return valueNoise(x, y) * 0.55f +
           valueNoise(x * 2.07f + 13.1f, y * 2.07f + 7.4f) * 0.28f +
           valueNoise(x * 4.13f + 3.7f, y * 4.13f + 19.2f) * 0.17f;
}

}  // namespace

bool decodeGrayscalePng(const uint8_t* pngData, size_t pngSize, DecodedGrayPng& out) {
    out = {};
    if (!pngData || pngSize < 33u) return false;
    static const uint8_t kSig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    if (std::memcmp(pngData, kSig, 8) != 0) return false;

    uint32_t w = 0, h = 0;
    uint8_t bitDepth = 0, colorType = 0, interlace = 0;
    std::vector<uint8_t> idat;

    size_t pos = 8u;
    while (pos + 12u <= pngSize) {
        const uint32_t len = readBe32(pngData + pos);
        const char* type = reinterpret_cast<const char*>(pngData + pos + 4u);
        if (pos + 12u + len > pngSize) return false;
        const uint8_t* chunkData = pngData + pos + 8u;

        if (std::memcmp(type, "IHDR", 4) == 0 && len >= 13u) {
            w = readBe32(chunkData + 0);
            h = readBe32(chunkData + 4);
            bitDepth = chunkData[8];
            colorType = chunkData[9];
            interlace = chunkData[12];
            if (bitDepth != 8u || colorType != 0u || interlace != 0u) {
                std::fprintf(stderr, "[opening] Unsupported PNG format (bd=%u ct=%u il=%u)\n",
                             bitDepth, colorType, interlace);
                return false;
            }
        } else if (std::memcmp(type, "IDAT", 4) == 0) {
            idat.insert(idat.end(), chunkData, chunkData + len);
        } else if (std::memcmp(type, "IEND", 4) == 0) {
            break;
        }
        pos += 12u + len;
    }

    if (w == 0 || h == 0 || idat.empty()) return false;
    const size_t stride = static_cast<size_t>(w) + 1u;
    std::vector<uint8_t> raw(stride * h);
    uLongf dstLen = static_cast<uLongf>(raw.size());
    if (uncompress(raw.data(), &dstLen, idat.data(), static_cast<uLong>(idat.size())) != Z_OK ||
        dstLen != raw.size()) {
        std::fprintf(stderr, "[opening] PNG zlib uncompress failed\n");
        return false;
    }

    out.width = w;
    out.height = h;
    out.pixels.resize(static_cast<size_t>(w) * h);
    for (uint32_t y = 0; y < h; ++y) {
        const uint8_t filter = raw[y * stride];
        const uint8_t* src = raw.data() + y * stride + 1u;
        uint8_t* dst = out.pixels.data() + static_cast<size_t>(y) * w;
        const uint8_t* prev = (y > 0u) ? (out.pixels.data() + static_cast<size_t>(y - 1u) * w) : nullptr;
        for (uint32_t x = 0; x < w; ++x) {
            const uint8_t a = (x > 0u) ? dst[x - 1u] : 0u;
            const uint8_t b = prev ? prev[x] : 0u;
            const uint8_t c = (prev && x > 0u) ? prev[x - 1u] : 0u;
            uint8_t v = src[x];
            switch (filter) {
                case 0: break;
                case 1: v = static_cast<uint8_t>(v + a); break;
                case 2: v = static_cast<uint8_t>(v + b); break;
                case 3: v = static_cast<uint8_t>(v + ((static_cast<int>(a) + static_cast<int>(b)) >> 1)); break;
                case 4: v = static_cast<uint8_t>(v + paethPredictor(a, b, c)); break;
                default: return false;
            }
            dst[x] = v;
        }
    }
    return true;
}

bool OpeningRenderer::init(const wgpu::Device& device,
                           const wgpu::Queue& queue,
                           const OpeningShaderSources& shaders,
                           const DecodedGrayPng& titleSdf,
                           uint32_t renderW,
                           uint32_t renderH) {
    ready_ = false;
    if (titleSdf.width == 0 || titleSdf.height == 0 || titleSdf.pixels.empty()) {
        std::fprintf(stderr, "[opening] Missing decoded title SDF image\n");
        return false;
    }

    renderW_ = std::max(8u, renderW);
    renderH_ = std::max(8u, renderH);
    sdfW_ = titleSdf.width;
    sdfH_ = titleSdf.height;

    hdrColor_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true,
                                      .copySrc = false, .copyDst = false,
                                      .label = "opening_hdr_color"});
    boltTrans_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = true,
                                      .copySrc = false, .copyDst = false,
                                      .label = "opening_bolt_trans"});
    normalBuf_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::RGBA16F,
                                      .renderAttachment = true, .sampled = false,
                                      .copySrc = false, .copyDst = false,
                                      .label = "opening_normals"});
    sceneDepth_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = renderW_, .height = renderH_,
                                      .format = gfx_wgpu::GlFormat::DEPTH32F,
                                      .renderAttachment = true, .sampled = false,
                                      .copySrc = false, .copyDst = false,
                                      .label = "opening_depth"});

    cloudArtTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 256u, .height = 256u,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "opening_cloud_art"});
    townTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 256u, .height = 88u,
                                      .format = gfx_wgpu::GlFormat::RGBA8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "opening_town"});
    windowsTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = 256u, .height = 88u,
                                      .format = gfx_wgpu::GlFormat::R8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "opening_windows"});
    sdfTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{.width = sdfW_, .height = sdfH_,
                                      .format = gfx_wgpu::GlFormat::R8,
                                      .sampled = true, .copySrc = false, .copyDst = true,
                                      .label = "opening_title_sdf"});

    // Populate procedural storm cloud strip (dramatic billowing thunderheads for standalone showcase).
    std::vector<uint8_t> clouds(256u * 256u * 4u);
    for (uint32_t y = 0; y < 256u; ++y) {
        const float v = static_cast<float>(y) / 255.0f;
        for (uint32_t x = 0; x < 256u; ++x) {
            const float u = static_cast<float>(x) / 255.0f;
            const float n = fbm2d(u * 6.0f, v * 5.0f);
            const float ridge = fbm2d(u * 12.0f + 4.3f, v * 9.0f + 2.1f);
            const float density = std::clamp((n * 0.72f + ridge * 0.38f - 0.14f) * 1.45f, 0.25f, 0.96f);
            const float bright = std::clamp(0.28f + 0.55f * ridge, 0.0f, 1.0f);
            const size_t i = (static_cast<size_t>(y) * 256u + x) * 4u;
            clouds[i + 0u] = static_cast<uint8_t>(std::lround((0.18f + 0.34f * bright) * 255.0f));
            clouds[i + 1u] = static_cast<uint8_t>(std::lround((0.20f + 0.32f * bright) * 255.0f));
            clouds[i + 2u] = static_cast<uint8_t>(std::lround((0.36f + 0.44f * bright) * 255.0f));
            clouds[i + 3u] = static_cast<uint8_t>(std::lround(density * 255.0f));
        }
    }
    cloudArtTex_.upload2D(queue, clouds.data(), 4u, 0, 0);

    // Subtle distant Narshe ridge silhouette + glowing amber windows at the bottom horizon.
    std::vector<uint8_t> town(256u * 88u * 4u, 0u);
    std::vector<uint8_t> wins(256u * 88u, 0u);
    for (uint32_t x = 0; x < 256u; ++x) {
        const float xf = static_cast<float>(x) / 255.0f;
        const float ridgeH = 26.0f + 22.0f * fbm2d(xf * 8.0f + 1.2f, 0.5f) +
                             ((x > 98u && x < 158u) ? 14.0f : 0.0f);
        const uint32_t topY = static_cast<uint32_t>(std::clamp(88.0f - ridgeH, 10.0f, 80.0f));
        for (uint32_t y = topY; y < 88u; ++y) {
            const size_t idx = static_cast<size_t>(y) * 256u + x;
            town[idx * 4u + 0u] = 48u;
            town[idx * 4u + 1u] = 52u;
            town[idx * 4u + 2u] = 74u;
            town[idx * 4u + 3u] = 255u;
            if (x > 90u && x < 166u && y > topY + 6u && (x % 7u == 0u) && (y % 8u == 0u)) {
                wins[idx] = ((x + y) & 1u) ? 230u : 120u;
            }
        }
    }
    townTex_.upload2D(queue, town.data(), 4u, 0, 0);
    windowsTex_.upload2D(queue, wins.data(), 1u, 0, 0);
    sdfTex_.upload2D(queue, titleSdf.pixels.data(), 1u, 0, 0);

    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::Repeat;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        linearRepeatSamp_ = device.CreateSampler(&sd);
    }
    {
        wgpu::SamplerDescriptor sd{};
        sd.minFilter = wgpu::FilterMode::Linear;
        sd.magFilter = wgpu::FilterMode::Linear;
        sd.addressModeU = wgpu::AddressMode::ClampToEdge;
        sd.addressModeV = wgpu::AddressMode::ClampToEdge;
        linearClampSamp_ = device.CreateSampler(&sd);
    }

    cloudsUbo_ = gfx_wgpu::Buffer::create(device, {240u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "opening_clouds_ubo"});
    boltsUbo_  = gfx_wgpu::Buffer::create(device, {224u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "opening_bolts_ubo"});
    titleUbo_  = gfx_wgpu::Buffer::create(device, {48u,  wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "opening_title_ubo"});

    wgpu::ShaderModule fsVertMod = compileWgsl(device, shaders.fullscreenVert, "opening_fs_vert");
    wgpu::ShaderModule cloudsMod = compileWgsl(device, shaders.stormCloudsFrag, "opening_storm_clouds");
    wgpu::ShaderModule boltsMod  = compileWgsl(device, shaders.stormBoltsFrag, "opening_storm_bolts");
    wgpu::ShaderModule titleMod  = compileWgsl(device, shaders.titleLogoFrag, "opening_title_logo");
    if (!fsVertMod || !cloudsMod || !boltsMod || !titleMod) {
        std::fprintf(stderr, "[opening] Failed compiling one or more WGSL shader modules\n");
        return false;
    }

    wgpu::BindGroupLayoutDescriptor emptyBgld{};
    emptyBgld.entryCount = 0;
    emptyBgl_ = device.CreateBindGroupLayout(&emptyBgld);

    // Pass 1: storm_clouds (MRT 2x RGBA16Float)
    {
        std::array<wgpu::BindGroupLayoutEntry, 7> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[3], 3, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setTexEntry(e[4], 4, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[5], 5, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[6], 6, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        cloudsBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupEntry, 7> be{};
        be[0].binding = 0; be[0].textureView = cloudArtTex_.defaultView();
        be[1].binding = 1; be[1].sampler = linearRepeatSamp_;
        be[2].binding = 2; be[2].textureView = townTex_.defaultView();
        be[3].binding = 3; be[3].sampler = linearClampSamp_;
        be[4].binding = 4; be[4].textureView = windowsTex_.defaultView();
        be[5].binding = 5; be[5].sampler = linearClampSamp_;
        be[6].binding = 6; be[6].buffer = cloudsUbo_.handle(); be[6].size = 240u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = cloudsBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        cloudsBg1_ = device.CreateBindGroup(&bgd);

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, cloudsBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{}; fs.module = cloudsMod; fs.entryPoint = "main"; fs.targetCount = targets.size(); fs.targets = targets.data();
        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        cloudsPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // Pass 2: storm_bolts (additive onto hdrColor_, MRT 2x RGBA16Float)
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        boltsBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupEntry, 3> be{};
        be[0].binding = 0; be[0].textureView = boltTrans_.defaultView();
        be[1].binding = 1; be[1].sampler = linearClampSamp_;
        be[2].binding = 2; be[2].buffer = boltsUbo_.handle(); be[2].size = 224u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = boltsBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        boltsBg1_ = device.CreateBindGroup(&bgd);

        wgpu::BlendState addBlend{};
        addBlend.color.operation = wgpu::BlendOperation::Add;
        addBlend.color.srcFactor = wgpu::BlendFactor::One;
        addBlend.color.dstFactor = wgpu::BlendFactor::One;
        addBlend.alpha.operation = wgpu::BlendOperation::Add;
        addBlend.alpha.srcFactor = wgpu::BlendFactor::Zero;
        addBlend.alpha.dstFactor = wgpu::BlendFactor::One;

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, boltsBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[0].blend = &addBlend;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;
        wgpu::FragmentState fs{}; fs.module = boltsMod; fs.entryPoint = "main"; fs.targetCount = targets.size(); fs.targets = targets.data();
        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.fragment = &fs;
        boltsPipe_ = device.CreateRenderPipeline(&rpd);
    }

    // Pass 3: title_logo (alpha blend + frag_depth write onto Depth32Float)
    {
        std::array<wgpu::BindGroupLayoutEntry, 3> e{};
        setTexEntry(e[0], 0, wgpu::ShaderStage::Fragment, wgpu::TextureSampleType::Float);
        setSampEntry(e[1], 1, wgpu::ShaderStage::Fragment, wgpu::SamplerBindingType::Filtering);
        setBufEntry(e[2], 2, wgpu::ShaderStage::Fragment, wgpu::BufferBindingType::Uniform);
        wgpu::BindGroupLayoutDescriptor bgld{}; bgld.entryCount = e.size(); bgld.entries = e.data();
        titleBgl1_ = device.CreateBindGroupLayout(&bgld);

        std::array<wgpu::BindGroupEntry, 3> be{};
        be[0].binding = 0; be[0].textureView = sdfTex_.defaultView();
        be[1].binding = 1; be[1].sampler = linearClampSamp_;
        be[2].binding = 2; be[2].buffer = titleUbo_.handle(); be[2].size = 48u;
        wgpu::BindGroupDescriptor bgd{}; bgd.layout = titleBgl1_; bgd.entryCount = be.size(); bgd.entries = be.data();
        titleBg1_ = device.CreateBindGroup(&bgd);

        wgpu::BlendState alphaBlend{};
        alphaBlend.color.operation = wgpu::BlendOperation::Add;
        alphaBlend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
        alphaBlend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
        alphaBlend.alpha.operation = wgpu::BlendOperation::Add;
        alphaBlend.alpha.srcFactor = wgpu::BlendFactor::One;
        alphaBlend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;

        std::array<wgpu::BindGroupLayout, 2> bgls = {emptyBgl_, titleBgl1_};
        wgpu::PipelineLayoutDescriptor pld{}; pld.bindGroupLayoutCount = bgls.size(); pld.bindGroupLayouts = bgls.data();
        std::array<wgpu::ColorTargetState, 2> targets{};
        targets[0].format = wgpu::TextureFormat::RGBA16Float;
        targets[0].blend = &alphaBlend;
        targets[1].format = wgpu::TextureFormat::RGBA16Float;
        wgpu::DepthStencilState dss{};
        dss.format = wgpu::TextureFormat::Depth32Float;
        dss.depthWriteEnabled = wgpu::OptionalBool::True;
        dss.depthCompare = wgpu::CompareFunction::Always;
        wgpu::FragmentState fs{}; fs.module = titleMod; fs.entryPoint = "main"; fs.targetCount = targets.size(); fs.targets = targets.data();
        wgpu::RenderPipelineDescriptor rpd{};
        rpd.layout = device.CreatePipelineLayout(&pld);
        rpd.vertex.module = fsVertMod; rpd.vertex.entryPoint = "main";
        rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
        rpd.primitive.cullMode = wgpu::CullMode::None;
        rpd.depthStencil = &dss;
        rpd.fragment = &fs;
        titlePipe_ = device.CreateRenderPipeline(&rpd);
    }

    ready_ = (cloudsPipe_ && boltsPipe_ && titlePipe_);
    return ready_;
}

void OpeningRenderer::uploadLiveCloudArt(const wgpu::Queue& queue, const uint8_t* rgba256x224) {
    if (!ready_ || !rgba256x224) return;
    wgpu::TexelCopyTextureInfo dst{};
    dst.texture = cloudArtTex_.handle();
    wgpu::TexelCopyBufferLayout layout{};
    layout.bytesPerRow = 256u * 4u;
    layout.rowsPerImage = 224u;
    wgpu::Extent3D ext{256u, 224u, 1u};
    queue.WriteTexture(&dst, rgba256x224, 256u * 224u * 4u, &layout, &ext);
}

void OpeningRenderer::renderToHdr(const wgpu::Device& /*device*/,
                                  const wgpu::Queue& queue,
                                  const wgpu::CommandEncoder& encoder,
                                  const OpeningParams& params) {
    if (!ready_) return;

    const float aspect = static_cast<float>(renderW_) / static_cast<float>(renderH_);
    const float t = params.time;

    // Animated lightning pulse energies across the 3 storm cloud planes (z=-120, -290, -460)
    const float flash0 = params.triggerBolts ? (0.58f + 0.35f * std::pow(std::max(0.0f, std::sin(t * 2.1f)), 2.0f)) : 0.0f;
    const float flash1 = params.triggerBolts ? (0.52f + 0.38f * std::pow(std::max(0.0f, std::sin(t * 1.7f + 1.3f)), 2.0f)) : 0.0f;
    const float flash2 = params.triggerBolts ? (0.45f + 0.25f * std::max(0.0f, std::cos(t * 1.3f))) : 0.0f;

    const float boltX0 = -72.0f + 14.0f * std::sin(t * 0.41f);
    const float boltX1 = 64.0f + 18.0f * std::cos(t * 0.37f);
    const float boltX2 = -8.0f + 22.0f * std::sin(t * 0.29f);

    // Pass 1 UBO: opening_storm_clouds.frag.wgsl (240 B)
    {
        std::array<uint8_t, 240> u{};
        putVec3(u, 0, 1.0f, 0.72f, 0.32f);   // uWindow0 (amber)
        putVec3(u, 16, 0.95f, 0.56f, 0.22f); // uWindow1 (warm hearth)
        putF32(u, 28, t);
        putF32(u, 32, aspect);
        putF32(u, 36, params.scroll);
        putF32(u, 40, params.cloudFade);
        putF32(u, 44, params.logoFade);
        putF32(u, 48, params.pan);
        putVec4(u, 64 + 0,  boltX0, 74.0f, -120.0f, flash0);
        putVec4(u, 64 + 16, boltX1, 82.0f, -290.0f, flash1);
        putVec4(u, 64 + 32, boltX2, 68.0f, -460.0f, flash2);
        putF32(u, 112 + 0,  params.triggerBolts ? 1.0f : 0.0f);
        putF32(u, 112 + 16, params.triggerBolts ? 1.0f : 0.0f);
        putF32(u, 112 + 32, 0.0f);
        putVec2(u, 160 + 0,  flash0, std::floor(t * 2.0f) + 1.0f);
        putVec2(u, 160 + 16, flash1, std::floor(t * 2.0f) + 7.0f);
        putVec2(u, 160 + 32, flash2, std::floor(t * 2.0f) + 13.0f);
        putF32(u, 208, params.boltReaction);
        putF32(u, 212, params.townFlash);
        cloudsUbo_.upload(queue, u.data(), u.size());

        std::array<wgpu::RenderPassColorAttachment, 2> ca{};
        ca[0].view = hdrColor_.defaultView();
        ca[0].loadOp = wgpu::LoadOp::Clear;
        ca[0].storeOp = wgpu::StoreOp::Store;
        ca[0].clearValue = {0.0, 0.0, 0.0, 1.0};
        ca[1].view = boltTrans_.defaultView();
        ca[1].loadOp = wgpu::LoadOp::Clear;
        ca[1].storeOp = wgpu::StoreOp::Store;
        ca[1].clearValue = {1.0, 1.0, 1.0, 1.0};
        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = ca.size();
        rpd.colorAttachments = ca.data();
        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(cloudsPipe_);
        pass.SetBindGroup(1, cloudsBg1_);
        pass.Draw(3u);
        pass.End();
    }

    // Pass 2 UBO: opening_storm_bolts.frag.wgsl (224 B)
    {
        std::array<uint8_t, 224> u{};
        putF32(u, 0, aspect);
        putF32(u, 4, params.cloudFade);
        putVec4(u, 16 + 0,  boltX0, 74.0f, -120.0f, flash0 * 0.95f);
        putVec4(u, 16 + 16, boltX1, 82.0f, -290.0f, flash1 * 0.85f);
        putVec4(u, 16 + 32, boltX2, 68.0f, -460.0f, flash2 * 0.65f);
        putF32(u, 64 + 0,  params.triggerBolts ? 1.0f : 0.0f);
        putF32(u, 64 + 16, params.triggerBolts ? 1.0f : 0.0f);
        putF32(u, 64 + 32, 0.0f);
        putVec3(u, 112 + 0,  boltX0, 74.0f, 0.0f);
        putVec3(u, 112 + 16, boltX1, 82.0f, 0.0f);
        putVec3(u, 112 + 32, boltX2, 68.0f, params.triggerBolts ? 0.35f : 0.0f);
        putVec2(u, 160 + 0,  flash0, std::floor(t * 2.0f) + 1.0f);
        putVec2(u, 160 + 16, flash1, std::floor(t * 2.0f) + 7.0f);
        putVec2(u, 160 + 32, flash2, std::floor(t * 2.0f) + 13.0f);
        putF32(u, 208, params.boltReaction);
        boltsUbo_.upload(queue, u.data(), u.size());

        std::array<wgpu::RenderPassColorAttachment, 2> ca{};
        ca[0].view = hdrColor_.defaultView();
        ca[0].loadOp = wgpu::LoadOp::Load;
        ca[0].storeOp = wgpu::StoreOp::Store;
        ca[1].view = normalBuf_.defaultView();
        ca[1].loadOp = wgpu::LoadOp::Clear;
        ca[1].storeOp = wgpu::StoreOp::Store;
        ca[1].clearValue = {0.0, 0.0, 0.0, 0.0};
        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = ca.size();
        rpd.colorAttachments = ca.data();
        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(boltsPipe_);
        pass.SetBindGroup(1, boltsBg1_);
        pass.Draw(3u);
        pass.End();
    }

    // Pass 3 UBO: opening_title_logo.frag.wgsl (48 B)
    {
        std::array<uint8_t, 48> u{};
        putF32(u, 0, t);
        putF32(u, 4, params.reveal);
        putF32(u, 8, aspect);
        putF32(u, 12, 0.5f); // uFocusDepth
        putF32(u, 16, params.brightness);
        putI32(u, 20, 0);    // uPostOverlay=0 -> output linear HDR for PostPipeline
        titleUbo_.upload(queue, u.data(), u.size());

        std::array<wgpu::RenderPassColorAttachment, 2> ca{};
        ca[0].view = hdrColor_.defaultView();
        ca[0].loadOp = wgpu::LoadOp::Load;
        ca[0].storeOp = wgpu::StoreOp::Store;
        ca[1].view = normalBuf_.defaultView();
        ca[1].loadOp = wgpu::LoadOp::Load;
        ca[1].storeOp = wgpu::StoreOp::Store;
        wgpu::RenderPassDepthStencilAttachment da{};
        da.view = sceneDepth_.defaultView();
        da.depthLoadOp = wgpu::LoadOp::Clear;
        da.depthStoreOp = wgpu::StoreOp::Store;
        da.depthClearValue = 1.0f;
        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = ca.size();
        rpd.colorAttachments = ca.data();
        rpd.depthStencilAttachment = &da;
        auto pass = encoder.BeginRenderPass(&rpd);
        pass.SetPipeline(titlePipe_);
        pass.SetBindGroup(1, titleBg1_);
        pass.Draw(3u);
        pass.End();
    }
}

}  // namespace render

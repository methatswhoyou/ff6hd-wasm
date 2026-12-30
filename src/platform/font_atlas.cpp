#include "font_atlas.hpp"

#include <ft2build.h>
#include FT_FREETYPE_H

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

namespace platform {

namespace {

constexpr const char* kTextShaderWgsl = R"(
struct ScreenParams {
    screenSize: vec2<f32>,
    _pad: vec2<f32>,
};

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ScreenParams;
@group(0) @binding(1) var uAtlas: texture_2d<f32>;

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let ndc = (in.pos / params.screenSize) * 2.0 - vec2<f32>(1.0, 1.0);
    out.pos = vec4<f32>(ndc.x, -ndc.y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = textureLoad(uAtlas, vec2<i32>(floor(in.uv)), 0);
    let c = in.color * texel;
    return c;
}
)";

struct TextVertex {
    float x, y;
    float u, v;
    float r, g, b, a;
};

struct alignas(16) ScreenUniform {
    float screenW;
    float screenH;
    float pad0;
    float pad1;
};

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
    return 0x3Fu;  // '?'
}

}  // namespace

bool FontAtlas::buildFromMemory(const uint8_t* ttfData, size_t ttfSize,
                                uint32_t pixelHeight, uint32_t atlasWidth) {
    glyphs_.clear();
    rgba_.clear();
    width_ = atlasWidth;
    height_ = 0;
    pixelHeight_ = pixelHeight;

    if (!ttfData || ttfSize == 0 || atlasWidth < 64u) {
        return false;
    }

    FT_Library lib = nullptr;
    if (FT_Init_FreeType(&lib) != 0) {
        std::fprintf(stderr, "[font] FT_Init_FreeType failed\n");
        return false;
    }

    FT_Face face = nullptr;
    if (FT_New_Memory_Face(lib, ttfData, static_cast<FT_Long>(ttfSize), 0, &face) != 0) {
        std::fprintf(stderr, "[font] FT_New_Memory_Face failed\n");
        FT_Done_FreeType(lib);
        return false;
    }

    FT_Select_Charmap(face, FT_ENCODING_UNICODE);
    if (FT_Set_Pixel_Sizes(face, 0, pixelHeight) != 0 && face->num_fixed_sizes > 0) {
        FT_Select_Size(face, 0);
    }

    constexpr uint32_t kPad = 1u;
    uint32_t penX = kPad;
    uint32_t penY = kPad;
    uint32_t shelfH = 0;
    uint32_t curHeight = 256u;
    rgba_.assign(static_cast<size_t>(width_) * curHeight * 4u, 0u);

    auto ensureHeight = [&](uint32_t neededY) {
        if (neededY <= curHeight) return;
        uint32_t newH = curHeight;
        while (newH < neededY) {
            newH += 256u;
        }
        rgba_.resize(static_cast<size_t>(width_) * newH * 4u, 0u);
        curHeight = newH;
    };

    FT_UInt glyphIndex = 0;
    FT_ULong charcode = FT_Get_First_Char(face, &glyphIndex);
    while (glyphIndex != 0) {
        if (charcode <= 0x10FFFFu) {
            // Matches ff6hd load flags 0x21004 (FT_LOAD_RENDER | FT_LOAD_MONOCHROME | FT_LOAD_TARGET_MONO)
            const FT_Int32 loadFlags = FT_LOAD_RENDER | FT_LOAD_MONOCHROME | FT_LOAD_TARGET_MONO;
            if (FT_Load_Glyph(face, glyphIndex, loadFlags) == 0) {
                FT_GlyphSlot slot = face->glyph;
                const FT_Bitmap& bmp = slot->bitmap;
                const uint32_t gw = bmp.width;
                const uint32_t gh = bmp.rows;

                GlyphMetrics gm{};
                gm.w = static_cast<uint16_t>(gw);
                gm.h = static_cast<uint16_t>(gh);
                gm.bearingX = static_cast<int16_t>(slot->bitmap_left);
                gm.bearingY = static_cast<int16_t>(slot->bitmap_top);
                gm.advance = static_cast<int16_t>(slot->advance.x >> 6);

                if (gw > 0 && gh > 0 && bmp.buffer != nullptr) {
                    if (penX + gw + kPad > width_) {
                        penX = kPad;
                        penY += shelfH + kPad;
                        shelfH = 0;
                    }
                    ensureHeight(penY + gh + kPad);
                    gm.x = static_cast<uint16_t>(penX);
                    gm.y = static_cast<uint16_t>(penY);

                    for (uint32_t y = 0; y < gh; ++y) {
                        const uint8_t* srcRow = (bmp.pitch >= 0)
                                                    ? (bmp.buffer + y * static_cast<uint32_t>(bmp.pitch))
                                                    : (bmp.buffer + (gh - 1u - y) * static_cast<uint32_t>(-bmp.pitch));
                        uint8_t* dstRow = rgba_.data() + (static_cast<size_t>(penY + y) * width_ + penX) * 4u;

                        if (bmp.pixel_mode == FT_PIXEL_MODE_MONO) {
                            for (uint32_t x = 0; x < gw; ++x) {
                                const bool lit = (srcRow[x >> 3] & (0x80u >> (x & 7u))) != 0u;
                                dstRow[x * 4u + 0u] = 255u;
                                dstRow[x * 4u + 1u] = 255u;
                                dstRow[x * 4u + 2u] = 255u;
                                dstRow[x * 4u + 3u] = lit ? 255u : 0u;
                            }
                        } else if (bmp.pixel_mode == FT_PIXEL_MODE_GRAY) {
                            for (uint32_t x = 0; x < gw; ++x) {
                                dstRow[x * 4u + 0u] = 255u;
                                dstRow[x * 4u + 1u] = 255u;
                                dstRow[x * 4u + 2u] = 255u;
                                dstRow[x * 4u + 3u] = srcRow[x];
                            }
                        }
                    }

                    penX += gw + kPad;
                    shelfH = std::max(shelfH, gh);
                }

                glyphs_[static_cast<uint32_t>(charcode)] = gm;
            }
        }
        charcode = FT_Get_Next_Char(face, charcode, &glyphIndex);
    }

    FT_Done_Face(face);
    FT_Done_FreeType(lib);

    const uint32_t usedHeight = std::max<uint32_t>(64u, penY + shelfH + kPad);
    // Round up to a multiple of 64 rows for clean GPU atlas dimensions.
    height_ = ((usedHeight + 63u) / 64u) * 64u;
    rgba_.resize(static_cast<size_t>(width_) * height_ * 4u, 0u);
    return !glyphs_.empty();
}

const GlyphMetrics* FontAtlas::findGlyph(uint32_t codepoint) const {
    auto it = glyphs_.find(codepoint);
    return (it == glyphs_.end()) ? nullptr : &it->second;
}

bool TextRenderer::init(const wgpu::Device& device, const wgpu::Queue& queue,
                        const FontAtlas& atlas, wgpu::TextureFormat targetFormat) {
    if (atlas.width() == 0 || atlas.height() == 0 || atlas.rgbaPixels().empty()) {
        return false;
    }
    atlas_ = &atlas;

    atlasTex_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = atlas.width(),
                    .height = atlas.height(),
                    .format = gfx_wgpu::GlFormat::RGBA8,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = true,
                    .label = "ui_japanese_atlas",
                });
    atlasTex_.upload2D(queue, atlas.rgbaPixels().data(), 4u, 0, 0);

    uniformBuf_ = gfx_wgpu::Buffer::create(
        device, {256u, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "text_screen_ubo"});

    vertexCapacityBytes_ = 1024u * 6u * sizeof(TextVertex);
    vertexBuf_ = gfx_wgpu::Buffer::create(
        device, {vertexCapacityBytes_, wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "text_vbo"});

    wgpu::ShaderSourceWGSL src{};
    src.code = kTextShaderWgsl;
    wgpu::ShaderModuleDescriptor sd{};
    sd.nextInChain = &src;
    sd.label = "text_renderer_wgsl";
    wgpu::ShaderModule mod = device.CreateShaderModule(&sd);
    if (!mod) {
        std::fprintf(stderr, "[font_atlas] Failed to compile text renderer WGSL module\n");
        return false;
    }
    shaderMod_ = std::move(mod);
    defaultFormat_ = targetFormat;
    pipelines_.clear();

    std::array<wgpu::BindGroupLayoutEntry, 2> bglE{};
    bglE[0].binding = 0;
    bglE[0].visibility = wgpu::ShaderStage::Vertex;
    bglE[0].buffer.type = wgpu::BufferBindingType::Uniform;
    bglE[1].binding = 1;
    bglE[1].visibility = wgpu::ShaderStage::Fragment;
    bglE[1].texture.sampleType = wgpu::TextureSampleType::Float;
    bglE[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;

    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = bglE.size();
    bgld.entries = bglE.data();
    bgl_ = device.CreateBindGroupLayout(&bgld);

    std::array<wgpu::BindGroupEntry, 2> bgE{};
    bgE[0].binding = 0;
    bgE[0].buffer = uniformBuf_.handle();
    bgE[0].size = sizeof(ScreenUniform);
    bgE[1].binding = 1;
    bgE[1].textureView = atlasTex_.defaultView();

    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = bgl_;
    bgd.entryCount = bgE.size();
    bgd.entries = bgE.data();
    bindGroup_ = device.CreateBindGroup(&bgd);

    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl_;
    pipelineLayout_ = device.CreatePipelineLayout(&pld);

    wgpu::RenderPipeline pipe = getOrCreatePipeline(device, targetFormat);
    return static_cast<bool>(pipe);
}

wgpu::RenderPipeline TextRenderer::getOrCreatePipeline(const wgpu::Device& device,
                                                       wgpu::TextureFormat targetFormat) {
    const uint32_t key = static_cast<uint32_t>(targetFormat);
    auto it = pipelines_.find(key);
    if (it != pipelines_.end()) {
        return it->second;
    }
    if (!shaderMod_ || !pipelineLayout_) {
        return {};
    }

    std::array<wgpu::VertexAttribute, 3> attrs{};
    attrs[0].format = wgpu::VertexFormat::Float32x2;
    attrs[0].offset = 0;
    attrs[0].shaderLocation = 0;
    attrs[1].format = wgpu::VertexFormat::Float32x2;
    attrs[1].offset = 8;
    attrs[1].shaderLocation = 1;
    attrs[2].format = wgpu::VertexFormat::Float32x4;
    attrs[2].offset = 16;
    attrs[2].shaderLocation = 2;

    wgpu::VertexBufferLayout vbl{};
    vbl.arrayStride = sizeof(TextVertex);
    vbl.stepMode = wgpu::VertexStepMode::Vertex;
    vbl.attributeCount = attrs.size();
    vbl.attributes = attrs.data();

    wgpu::BlendState blend{};
    blend.color.operation = wgpu::BlendOperation::Add;
    blend.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
    blend.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
    blend.alpha.operation = wgpu::BlendOperation::Add;
    blend.alpha.srcFactor = wgpu::BlendFactor::One;
    blend.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;

    wgpu::ColorTargetState target{};
    target.format = targetFormat;
    target.blend = &blend;

    wgpu::FragmentState fs{};
    fs.module = shaderMod_;
    fs.entryPoint = "fs_main";
    fs.targetCount = 1;
    fs.targets = &target;

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = pipelineLayout_;
    rpd.vertex.module = shaderMod_;
    rpd.vertex.entryPoint = "vs_main";
    rpd.vertex.bufferCount = 1;
    rpd.vertex.buffers = &vbl;
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;

    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    pipelines_[key] = pipe;
    return pipe;
}

void TextRenderer::drawUtf8(const wgpu::Device& device, const wgpu::Queue& queue,
                            const wgpu::RenderPassEncoder& pass,
                            const std::string& utf8, float x, float y, float scale,
                            uint32_t screenW, uint32_t screenH, const float color[4],
                            wgpu::TextureFormat targetFormat) {
    if (!atlas_ || utf8.empty()) return;
    const wgpu::TextureFormat fmt =
        (targetFormat == wgpu::TextureFormat::Undefined) ? defaultFormat_ : targetFormat;
    wgpu::RenderPipeline pipe = getOrCreatePipeline(device, fmt);
    if (!pipe) return;

    std::vector<TextVertex> verts;
    verts.reserve(utf8.size() * 6u);

    float penX = x;
    const float baselineY = y + static_cast<float>(atlas_->pixelHeight()) * scale;

    size_t i = 0;
    while (i < utf8.size()) {
        const uint32_t cp = nextUtf8Codepoint(utf8, i);
        if (cp == '\n') {
            penX = x;
            continue;
        }
        const GlyphMetrics* gm = atlas_->findGlyph(cp);
        if (!gm) {
            gm = atlas_->findGlyph('?');
            if (!gm) continue;
        }
        if (gm->w > 0 && gm->h > 0) {
            const float x0 = penX + static_cast<float>(gm->bearingX) * scale;
            const float y0 = baselineY - static_cast<float>(gm->bearingY) * scale;
            const float x1 = x0 + static_cast<float>(gm->w) * scale;
            const float y1 = y0 + static_cast<float>(gm->h) * scale;

            const float u0 = static_cast<float>(gm->x);
            const float v0 = static_cast<float>(gm->y);
            const float u1 = u0 + static_cast<float>(gm->w);
            const float v1 = v0 + static_cast<float>(gm->h);

            const float r = color[0], g = color[1], b = color[2], a = color[3];
            verts.push_back({x0, y0, u0, v0, r, g, b, a});
            verts.push_back({x1, y0, u1, v0, r, g, b, a});
            verts.push_back({x0, y1, u0, v1, r, g, b, a});
            verts.push_back({x1, y0, u1, v0, r, g, b, a});
            verts.push_back({x1, y1, u1, v1, r, g, b, a});
            verts.push_back({x0, y1, u0, v1, r, g, b, a});
        }
        penX += static_cast<float>(gm->advance) * scale;
    }

    if (verts.empty()) return;

    const uint64_t neededBytes = static_cast<uint64_t>(verts.size()) * sizeof(TextVertex);
    if (neededBytes > vertexCapacityBytes_) {
        vertexCapacityBytes_ = neededBytes * 2u;
        vertexBuf_ = gfx_wgpu::Buffer::create(
            device, {vertexCapacityBytes_, wgpu::BufferUsage::Vertex | wgpu::BufferUsage::CopyDst, "text_vbo"});
    }

    ScreenUniform su{static_cast<float>(screenW), static_cast<float>(screenH), 0.0f, 0.0f};
    uniformBuf_.upload(queue, &su, sizeof(su));
    vertexBuf_.upload(queue, verts.data(), neededBytes);

    pass.SetPipeline(pipe);
    pass.SetBindGroup(0, bindGroup_);
    pass.SetVertexBuffer(0, vertexBuf_.handle(), 0, neededBytes);
    pass.Draw(static_cast<uint32_t>(verts.size()));
}

}  // namespace platform

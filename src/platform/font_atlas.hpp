#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "../gfx_wgpu/wgpu_resources.hpp"

namespace platform {

struct GlyphMetrics {
    uint16_t x = 0;
    uint16_t y = 0;
    uint16_t w = 0;
    uint16_t h = 0;
    int16_t bearingX = 0;
    int16_t bearingY = 0;
    int16_t advance = 0;
};

// FreeType 12px monochrome glyph atlas loader mirroring ff6hd's exact 10 FT_* calls at 0x1315ed0.
class FontAtlas {
public:
    bool buildFromMemory(const uint8_t* ttfData, size_t ttfSize,
                         uint32_t pixelHeight = 12u, uint32_t atlasWidth = 1024u);

    const GlyphMetrics* findGlyph(uint32_t codepoint) const;
    uint32_t glyphCount() const { return static_cast<uint32_t>(glyphs_.size()); }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint32_t pixelHeight() const { return pixelHeight_; }
    const std::vector<uint8_t>& rgbaPixels() const { return rgba_; }

private:
    std::unordered_map<uint32_t, GlyphMetrics> glyphs_;
    std::vector<uint8_t> rgba_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t pixelHeight_ = 12;
};

// Core-WebGPU textured-quad text renderer using FontAtlas and textureLoad nearest sampling
// (mirroring extracted/shaders/ui/ui.frag mode 5).
class TextRenderer {
public:
    bool init(const wgpu::Device& device, const wgpu::Queue& queue, const FontAtlas& atlas,
              wgpu::TextureFormat targetFormat = wgpu::TextureFormat::RGBA8Unorm);

    wgpu::RenderPipeline getOrCreatePipeline(const wgpu::Device& device,
                                             wgpu::TextureFormat targetFormat);

    void drawUtf8(const wgpu::Device& device, const wgpu::Queue& queue,
                  const wgpu::RenderPassEncoder& pass,
                  const std::string& utf8, float x, float y, float scale,
                  uint32_t screenW, uint32_t screenH, const float color[4],
                  wgpu::TextureFormat targetFormat = wgpu::TextureFormat::Undefined);

    bool isReady() const { return !pipelines_.empty(); }

private:
    const FontAtlas* atlas_ = nullptr;
    gfx_wgpu::Texture atlasTex_;
    gfx_wgpu::Buffer uniformBuf_;
    gfx_wgpu::Buffer vertexBuf_;
    uint64_t vertexCapacityBytes_ = 0;
    wgpu::BindGroupLayout bgl_;
    wgpu::BindGroup bindGroup_;
    wgpu::ShaderModule shaderMod_;
    wgpu::PipelineLayout pipelineLayout_;
    wgpu::TextureFormat defaultFormat_ = wgpu::TextureFormat::RGBA8Unorm;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> pipelines_;
};

}  // namespace platform

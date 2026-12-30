#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "../gfx_wgpu/wgpu_resources.hpp"
#include "../platform/font_atlas.hpp"

namespace render {

struct UiShaderSources {
    const char* blurFrag = nullptr;     // ui_blur.frag.wgsl
    const char* backdropFrag = nullptr; // ui_backdrop.frag.wgsl
    const char* uiVert = nullptr;       // ui_ui.vert.wgsl
    const char* uiFrag = nullptr;       // ui_ui.frag.wgsl
};

struct UiVertex {
    float x = 0.0f, y = 0.0f;           // loc 0: aPos
    float u = 0.0f, v = 0.0f;           // loc 1: aUv
    float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f; // loc 2: aColor
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f; // loc 3: aParams
};
static_assert(sizeof(UiVertex) == 48u, "UiVertex must match 48B layout in ui_ui.vert.wgsl");

// Real ff6hd UI overlay renderer using Phase 3 generated WGSL shaders:
//   Pass 1-2: ui_blur.frag.wgsl     (separable 5-tap Gaussian blur at half-res)
//   Pass 3:   ui_backdrop.frag.wgsl (frosted glass blur + vignette dimmer)
//   Pass 4:   ui_ui.{vert,frag}.wgsl (SDF rounded rects mode=2 + FreeType Japanese atlas mode=5)
class UiOverlayRenderer {
public:
    bool init(const wgpu::Device& device,
              const wgpu::Queue& queue,
              const UiShaderSources& shaders,
              uint32_t renderW,
              uint32_t renderH,
              wgpu::TextureFormat targetFormat);

    bool uploadFontAtlas(const wgpu::Device& device,
                         const wgpu::Queue& queue,
                         const platform::FontAtlas& atlas);

    void beginBatch();
    void addRoundedRect(float x, float y, float w, float h, float radius,
                        float r, float g, float b, float a);
    void addTextUtf8(const std::string& utf8, float x, float y, float scale,
                     float r, float g, float b, float a);

    // Runs blur passes on srcView (renderW x renderH) and composites backdrop + queued UI onto targetView.
    void render(const wgpu::Device& device,
                const wgpu::Queue& queue,
                const wgpu::CommandEncoder& encoder,
                const wgpu::TextureView& srcView,
                const wgpu::TextureView& targetView,
                wgpu::TextureFormat targetFormat,
                float blurAlpha = 0.80f,
                float dimAlpha = 0.55f);

    bool isReady() const { return ready_; }
    size_t queuedVertexCount() const { return vertices_.size(); }
    uint64_t bindGroupCreateCount() const { return bgCreateCount_; }
    uint64_t pipelineCreateCount() const { return pipeCreateCount_; }

private:
    wgpu::RenderPipeline getOrCreateBackdropPipeline(const wgpu::Device& device,
                                                     wgpu::TextureFormat targetFormat);
    wgpu::RenderPipeline getOrCreateUiPipeline(const wgpu::Device& device,
                                               wgpu::TextureFormat targetFormat);
    void rebuildUiBindGroup(const wgpu::Device& device);

    bool ready_ = false;
    uint32_t renderW_ = 512u;
    uint32_t renderH_ = 448u;
    uint32_t blurW_ = 256u;
    uint32_t blurH_ = 224u;

    const platform::FontAtlas* font_ = nullptr;
    gfx_wgpu::Texture blurTmp_;
    gfx_wgpu::Texture blurOut_;
    gfx_wgpu::Texture jpAtlasTex_;
    gfx_wgpu::Texture dummyWhite_;

    wgpu::Sampler linearClampSamp_;

    gfx_wgpu::Buffer blurUbo_;     // 2 * 256 B aligned slices
    gfx_wgpu::Buffer backdropUbo_; // 2 * 256 B aligned slices (dim + blur)
    gfx_wgpu::Buffer uiVertUbo_;   // 32 B
    gfx_wgpu::Buffer uiFragUbo_;   // 16 B
    gfx_wgpu::Buffer vertexBuf_;
    uint64_t vertexCapBytes_ = 0u;

    wgpu::BindGroupLayout emptyBgl_;
    wgpu::BindGroupLayout blurBgl1_;
    wgpu::BindGroupLayout backdropBgl1_;
    wgpu::BindGroupLayout uiBgl0_;
    wgpu::BindGroupLayout uiBgl1_;

    WGPUTextureView cachedBlur0View_ = nullptr;
    wgpu::BindGroup emptyBg_;
    wgpu::BindGroup blurBg0_;
    wgpu::BindGroup blurBg1_;
    wgpu::BindGroup backdropBg_;
    wgpu::BindGroup uiBg0_;
    wgpu::BindGroup uiBg1_;

    wgpu::ShaderModule fsVertMod_;
    wgpu::ShaderModule blurMod_;
    wgpu::ShaderModule backdropMod_;
    wgpu::ShaderModule uiVertMod_;
    wgpu::ShaderModule uiFragMod_;

    wgpu::PipelineLayout backdropLayout_;
    wgpu::PipelineLayout uiLayout_;

    wgpu::RenderPipeline blurPipe_;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> backdropPipes_;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> uiPipes_;

    std::vector<UiVertex> vertices_;
    uint64_t bgCreateCount_ = 0u;
    uint64_t pipeCreateCount_ = 0u;
};

}  // namespace render

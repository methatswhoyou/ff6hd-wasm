#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "../gfx_wgpu/wgpu_resources.hpp"

namespace render {

struct OpeningShaderSources {
    const char* fullscreenVert = nullptr;  // common_fullscreen.vert.wgsl (vUv.y=1 top, 0 bottom)
    const char* stormCloudsFrag = nullptr; // opening_storm_clouds.frag.wgsl
    const char* stormBoltsFrag = nullptr;  // opening_storm_bolts.frag.wgsl
    const char* titleLogoFrag = nullptr;   // opening_title_logo.frag.wgsl
};

struct OpeningParams {
    float time = 3.8f;
    float titleTime = -1.0f;  // When >= 0, decouples title_logo.frag card/reveal timing from cloud/bolt animation
    float reveal = 10.5f;
    float scroll = 512.0f;    // Positions Narshe ridge (uScroll - 536..624) along bottom horizon
    float cloudFade = 1.0f;
    float logoFade = 0.0f;    // 0 = native ff6hd peakPass (dark storm sky + sharp volumetric lightning rims)
    float pan = 0.0f;
    float boltReaction = 1.0f;
    float townFlash = 1.0f;
    float brightness = 1.0f;
    bool triggerBolts = true;
    bool useWidescreenTitleAspect = true;
};

struct DecodedGrayPng {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> pixels;
};

// Minimal RFC 2083 8-bit grayscale (color_type=0) PNG decoder using zlib.
bool decodeGrayscalePng(const uint8_t* pngData, size_t pngSize, DecodedGrayPng& out);

// Real ff6hd opening sequence renderer using Phase 3 generated WGSL shaders:
//   Pass 1: opening_storm_clouds.frag.wgsl -> MRT (hdrColor_, boltTrans_)
//   Pass 2: opening_storm_bolts.frag.wgsl  -> additive onto hdrColor_ + normalBuf_
//   Pass 3: opening_title_logo.frag.wgsl   -> frag_depth + alpha blend onto hdrColor_ + normalBuf_
class OpeningRenderer {
public:
    bool init(const wgpu::Device& device,
              const wgpu::Queue& queue,
              const OpeningShaderSources& shaders,
              const DecodedGrayPng& titleSdf,
              uint32_t renderW,
              uint32_t renderH);

    // Optional live SNES storm cloud strip upload (256x224 RGBA8).
    void uploadLiveCloudArt(const wgpu::Queue& queue, const uint8_t* rgba256x224);

    void renderToHdr(const wgpu::Device& device,
                     const wgpu::Queue& queue,
                     const wgpu::CommandEncoder& encoder,
                     const OpeningParams& params);

    wgpu::TextureView hdrColorView() const { return hdrColor_.defaultView(); }
    uint32_t width() const { return renderW_; }
    uint32_t height() const { return renderH_; }
    uint32_t sdfWidth() const { return sdfW_; }
    uint32_t sdfHeight() const { return sdfH_; }
    bool isReady() const { return ready_; }
    uint64_t bindGroupCreateCount() const { return ready_ ? 3u : 0u; }
    uint64_t pipelineCreateCount() const { return ready_ ? 3u : 0u; }

private:
    bool ready_ = false;
    uint32_t renderW_ = 512u;
    uint32_t renderH_ = 448u;
    uint32_t sdfW_ = 0u;
    uint32_t sdfH_ = 0u;

    gfx_wgpu::Texture hdrColor_;
    gfx_wgpu::Texture boltTrans_;
    gfx_wgpu::Texture normalBuf_;
    gfx_wgpu::Texture sceneDepth_;

    gfx_wgpu::Texture cloudArtTex_;
    gfx_wgpu::Texture townTex_;
    gfx_wgpu::Texture windowsTex_;
    gfx_wgpu::Texture sdfTex_;

    wgpu::Sampler linearRepeatSamp_;
    wgpu::Sampler linearClampSamp_;

    gfx_wgpu::Buffer cloudsUbo_; // 240 B
    gfx_wgpu::Buffer boltsUbo_;  // 224 B
    gfx_wgpu::Buffer titleUbo_;  // 48 B

    wgpu::BindGroupLayout emptyBgl_;
    wgpu::BindGroupLayout cloudsBgl1_;
    wgpu::BindGroupLayout boltsBgl1_;
    wgpu::BindGroupLayout titleBgl1_;

    wgpu::BindGroup emptyBg_;
    wgpu::BindGroup cloudsBg1_;
    wgpu::BindGroup boltsBg1_;
    wgpu::BindGroup titleBg1_;

    wgpu::RenderPipeline cloudsPipe_;
    wgpu::RenderPipeline boltsPipe_;
    wgpu::RenderPipeline titlePipe_;
};

}  // namespace render

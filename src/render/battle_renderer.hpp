#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "../ff6/battle_state.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "snes_gpu_state.hpp"

namespace render {

struct BattleShaderSources {
    const char* fullscreenVert = nullptr;
    const char* blobVert = nullptr;
    const char* blobFrag = nullptr;
    const char* shaftVert = nullptr;
    const char* shaftFrag = nullptr;
    const char* particleVert = nullptr;
    const char* particleFrag = nullptr;
    const char* spellVert = nullptr;
    const char* spellElementalFrag = nullptr;
    const char* frostFrag = nullptr;
    const char* glowFrag = nullptr;
};

struct BattleCamera {
    float view[16] = {};
    float proj[16] = {};
    float viewProj[16] = {};
    float lightVPShadow[16] = {};
    float lightVPFrag[16] = {};
    float eye[3] = {0.0f, 82.0f, 215.0f};
    float camRight[3] = {1.0f, 0.0f, 0.0f};
    float camUp[3] = {0.0f, 0.92f, -0.38f};
    float nearZ = 12.0f;
    float farZ = 1200.0f;
    float focalDepth = 0.85f;
};

struct BattleShaftDesc {
    float source[3] = {-75.0f, 115.0f, -65.0f};
    float end[3] = {-30.0f, 0.0f, 25.0f};
    float color[3] = {0.32f, 0.42f, 0.65f};
};

struct BattleGlowDesc {
    float screenX = 256.0f;
    float screenY = 180.0f;
    float radiusPx = 64.0f;
    float viewZ = 200.0f;
    float color[3] = {0.55f, 0.85f, 1.0f};
    float depthTol = 80.0f;
};

struct BattleRenderParams {
    BattleCamera camera;
    float time = 0.0f;
    bool enableBlobs = true;
    bool enableShafts = true;
    bool enableParticles = true;
    bool enableGlows = true;
    bool enableUiOverlay = true;
    float dofStrength = 0.45f;
    float bloomStrength = 0.22f;
    float particleColor[3] = {0.78f, 0.88f, 1.0f};
    std::vector<BattleShaftDesc> shafts;
    std::vector<BattleGlowDesc> glows;
};

// 8-pass Core-WebGPU Battle HD-2D & VFX renderer (<= 8 sampled textures per stage):
//   Pass 1: 1024x1024 Depth32Float shadow map (stage + actor cards)
//   Pass 2: MRT Stage + Backdrop + 3D Actor cards (hdrColor_, normalBuf_, depthColor_, sceneDepth_)
//   Pass 3: Real Phase 3 battle_blob.{vert,frag}.wgsl contact shadows
//   Pass 4: Real Phase 3 battle_stage_shaft.{vert,frag}.wgsl additive light shafts
//   Pass 5: Real Phase 3 battle_particle.{vert,frag}.wgsl ambient snow/dust motes
//   Pass 6: Real Phase 3 battle_spell.vert + battle_spell_elemental.frag (+ optional battle_frost.frag)
//   Pass 7: Real Phase 3 fx_glow.frag.wgsl depth-aware additive glows
//   Pass 8: Tilt-shift DoF + Bloom + ACES tonemap + crisp SNES BG3 ATB menu composite -> targetView
class BattleRenderer {
public:
    static constexpr uint32_t kShadowSize = 1024u;
    static constexpr uint32_t kParticleCount = 48u;
    static constexpr uint32_t kMaxShafts = 4u;

    bool init(const wgpu::Device& device,
              const BattleShaderSources& shaders,
              uint32_t renderW,
              uint32_t renderH,
              wgpu::TextureFormat targetFormat);

    wgpu::RenderPipeline getOrCreatePostPipeline(const wgpu::Device& device,
                                                 wgpu::TextureFormat targetFormat);

    static BattleCamera buildBattleCamera(uint32_t outW, uint32_t outH);

    void render(const wgpu::Device& device,
                const wgpu::Queue& queue,
                const wgpu::CommandEncoder& encoder,
                const SnesGpuState& snesGpu,
                const ff6::BattleSceneState& battle,
                const BattleRenderParams& params,
                const wgpu::TextureView& targetView,
                wgpu::TextureFormat targetFormat,
                uint32_t outW,
                uint32_t outH);

    bool isReady() const { return ready_; }
    uint64_t bindGroupCreateCount() const { return bgCreateCount_; }
    uint64_t pipelineCreateCount() const { return pipeCreateCount_; }

private:
    bool ready_ = false;
    uint32_t renderW_ = 512u;
    uint32_t renderH_ = 448u;

    // Render targets
    gfx_wgpu::Texture shadowDepth_;
    gfx_wgpu::Texture hdrColor_;
    gfx_wgpu::Texture sceneCopy_;
    gfx_wgpu::Texture normalBuf_;
    gfx_wgpu::Texture depthColor_;
    gfx_wgpu::Texture focusBuf_;
    gfx_wgpu::Texture sceneDepth_;
    gfx_wgpu::Texture dummyRgba8_;

    // Samplers
    wgpu::Sampler shadowCmpSampler_;
    wgpu::Sampler linearClampSampler_;

    // Geometry buffers
    gfx_wgpu::Buffer stageVbo_;
    gfx_wgpu::Buffer stageIbo_;
    uint32_t stageIdxCount_ = 0;

    gfx_wgpu::Buffer actorVbo_;
    gfx_wgpu::Buffer actorIbo_;
    uint64_t actorVboCap_ = 0;
    uint64_t actorIboCap_ = 0;

    gfx_wgpu::Buffer blobVbo_;
    uint64_t blobVboCap_ = 0;

    gfx_wgpu::Buffer particleVbo_;

    // Uniform buffers
    gfx_wgpu::Buffer shadowUbo_;
    gfx_wgpu::Buffer stageUbo_;
    gfx_wgpu::Buffer actorUbo_;
    gfx_wgpu::Buffer blobVertUbo_;
    gfx_wgpu::Buffer blobFragUbo_;
    gfx_wgpu::Buffer shaftVertUbo_; // 4 * 256 B
    gfx_wgpu::Buffer shaftFragUbo_; // 4 * 256 B
    gfx_wgpu::Buffer particleVertUbo_;
    gfx_wgpu::Buffer particleFragUbo_;
    gfx_wgpu::Buffer spellVertUbo_;
    gfx_wgpu::Buffer spellFragUbo_;
    gfx_wgpu::Buffer frostFragUbo_;
    gfx_wgpu::Buffer glowFragUbo_;
    gfx_wgpu::Buffer postUbo_;

    // Pipelines, BGLs & cached BindGroups
    wgpu::BindGroupLayout shadowBgl_;
    wgpu::RenderPipeline shadowPipe_;
    wgpu::BindGroup shadowBg_;

    wgpu::BindGroupLayout stageBgl_;
    wgpu::RenderPipeline stagePipe_;
    wgpu::BindGroup stageBg_;

    wgpu::BindGroupLayout actorBgl_;
    wgpu::RenderPipeline actorPipe_;
    wgpu::BindGroup actorBg_;

    wgpu::BindGroupLayout blobBgl0_;
    wgpu::BindGroupLayout blobBgl1_;
    wgpu::RenderPipeline blobPipe_;
    wgpu::BindGroup blobBg0_;
    wgpu::BindGroup blobBg1_;

    wgpu::BindGroupLayout shaftBgl0_;
    wgpu::BindGroupLayout shaftBgl1_;
    wgpu::RenderPipeline shaftPipe_;
    std::array<wgpu::BindGroup, kMaxShafts> shaftBg0_;
    std::array<wgpu::BindGroup, kMaxShafts> shaftBg1_;

    wgpu::BindGroupLayout particleBgl0_;
    wgpu::BindGroupLayout particleBgl1_;
    wgpu::RenderPipeline particlePipe_;
    wgpu::BindGroup particleBg0_;
    wgpu::BindGroup particleBg1_;

    wgpu::BindGroupLayout spellBgl0_;
    wgpu::BindGroupLayout spellBgl1_;
    wgpu::RenderPipeline spellPipe_;
    wgpu::BindGroup spellBg0_;
    wgpu::BindGroup spellBg1_;

    wgpu::BindGroup emptyBg_;

    wgpu::BindGroupLayout frostBgl1_;
    wgpu::RenderPipeline frostPipe_;
    wgpu::BindGroup frostBg1_;

    wgpu::BindGroupLayout glowBgl1_;
    wgpu::RenderPipeline glowPipe_;
    wgpu::BindGroup glowBg1_;

    wgpu::BindGroupLayout postBgl_;
    wgpu::PipelineLayout postLayout_;
    wgpu::ShaderModule postMod_;
    std::unordered_map<uint32_t, wgpu::RenderPipeline> postPipes_;
    wgpu::BindGroup postBg_;

    WGPUTexture cachedSnesKey_ = nullptr;
    uint64_t bgCreateCount_ = 0u;
    uint64_t pipeCreateCount_ = 0u;
};

}  // namespace render

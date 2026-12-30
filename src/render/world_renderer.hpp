#pragma once

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "../ff6/game_state.hpp"
#include "../ff6/world_state.hpp"
#include "../gfx_wgpu/terrain_lod_wgpu.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "snes_gpu_state.hpp"

namespace render {

struct WorldShaderSources {
    const char* hfClassifyComp = nullptr;
    const char* hfBlurComp = nullptr;
    const char* hfCombineComp = nullptr;
    const char* fullscreenVert = nullptr;
    const char* skyFrag = nullptr;
    const char* depthFrag = nullptr;
    const char* terrainFrag = nullptr;
    const char* blobVert = nullptr;
    const char* blobFrag = nullptr;
};

struct WorldCamera {
    float view[16] = {};
    float viewProj[16] = {};
    float invViewProj[16] = {};
    float lightVPShadow[16] = {};
    float lightVPFrag[16] = {};
    float eye[3] = {2048.0f, 140.0f, 2233.0f};
    float camFwd[3] = {0.0f, -0.58f, -0.81f};
    float camRight[3] = {1.0f, 0.0f, 0.0f};
    float bendCenter[2] = {2048.0f, 2048.0f};
    float curvature = 0.00020f;
    float focalDepth = 0.85f;
};

struct WorldBlobInstance {
    float x = 2048.0f;
    float z = 2048.0f;
    float radiusX = 12.0f;
    float radiusZ = 10.0f;
    float strength = 0.55f;
    float depthBias = 3.0f;
    float isAir = 0.0f;
    float turnRad = 0.0f;
};

struct WorldSpriteBillboard {
    float x = 2048.0f;
    float z = 2048.0f;
    float yOffset = 0.0f;
    float size = 16.0f;
    uint16_t tile = 0;
    uint8_t palette = 0;
    bool hflip = false;
    bool vflip = false;
    bool large = true;
};

struct WorldRenderParams {
    WorldCamera camera;
    float time = 0.0f;
    bool ruinWorld = false;
    float cloudShadow = 0.30f;
    float skyClouds = 0.85f;
    float dofStrength = 0.70f;
    float bloomStrength = 0.16f;
    float blobXray = 0.0f;
    float lodScale = 160.0f;
    float patchSize = 64.0f;
    uint32_t patchCount = 16u;  // 16x16 = 1024x1024 world window around focus
    uint32_t objTileBase1 = 0u;
    std::vector<WorldBlobInstance> blobs;
    std::vector<WorldSpriteBillboard> sprites;
};

// 7-pass Core-WebGPU HD-2D World Map renderer combining Phase 3 compute-LOD terrain
// with the real generated world/ WGSL shaders (<= 10 sampled textures per stage):
//   Heightfield (on map/palette change): hf_classify -> 4x hf_blur -> hf_combine
//   Pass 1: TerrainLodPipeline compute frustum cull + 7-tier LOD selection
//   Pass 2: 1024x1024 Depth32Float shadow map (terrain_lod.vert + world_depth.frag)
//   Pass 3: Sky dome MRT (common_fullscreen.vert + world_sky.frag)
//   Pass 4: Curved terrain MRT (terrain_lod.vert + world_terrain.frag, DrawIndexedIndirect)
//   Pass 5: Ground-conforming contact blobs (world_blob.{vert,frag})
//   Pass 6: 3D upright OAM sprites (curved world space, 4bpp VRAM decode)
//   Pass 7: Tilt-shift DoF + Bloom + ACES tonemap + vignette -> targetView
class WorldRenderer {
public:
    static constexpr uint32_t kHfRes = 256u;
    static constexpr uint32_t kShadowSize = 1024u;
    static constexpr float kWorldPx = 4096.0f;
    static constexpr uint32_t kMaxBlobs = 64u;

    bool init(const wgpu::Device& device,
              const WorldShaderSources& shaders,
              uint32_t renderW,
              uint32_t renderH,
              wgpu::TextureFormat targetFormat);

    wgpu::RenderPipeline getOrCreatePostPipeline(const wgpu::Device& device,
                                                 wgpu::TextureFormat targetFormat);

    static WorldCamera buildWorldCamera(float focusX,
                                        float focusY,
                                        float focusZ,
                                        float yawRad,
                                        ff6::WorldVehicle vehicle,
                                        float altitude,
                                        uint32_t outW,
                                        uint32_t outH);

    // Uploads uLut/uMat and dispatches world_hf_classify -> 4x world_hf_blur -> world_hf_combine.
    void rebuildHeightfield(const wgpu::Device& device,
                            const wgpu::Queue& queue,
                            const wgpu::CommandEncoder& encoder,
                            const SnesGpuState& snesGpu,
                            const ff6::WorldLutData& lutData);

    void render(const wgpu::Device& device,
                const wgpu::Queue& queue,
                const wgpu::CommandEncoder& encoder,
                const SnesGpuState& snesGpu,
                const WorldRenderParams& params,
                const wgpu::TextureView& targetView,
                wgpu::TextureFormat targetFormat,
                uint32_t outW,
                uint32_t outH);

    bool isReady() const { return ready_; }
    const gfx_wgpu::Texture& heightfieldTexture() const { return hfHeight_; }
    const gfx_wgpu::TerrainLodPipeline& terrainLod() const { return terrainLod_; }
    uint64_t bindGroupCreateCount() const { return bgCreateCount_ + terrainLod_.bindGroupCreateCount(); }
    uint64_t pipelineCreateCount() const { return pipeCreateCount_; }

private:
    bool ready_ = false;
    uint32_t renderW_ = 512u;
    uint32_t renderH_ = 448u;

    gfx_wgpu::TerrainLodPipeline terrainLod_;

    // World LUT & material textures
    gfx_wgpu::Texture lutTex_;
    gfx_wgpu::Texture matTex_;

    // Heightfield compute pipeline textures (256x256 RGBA16Float)
    gfx_wgpu::Texture hfClass_;
    gfx_wgpu::Texture hfTmp_;
    gfx_wgpu::Texture hfSmall_;
    gfx_wgpu::Texture hfLarge_;
    gfx_wgpu::Texture hfHeight_;
    gfx_wgpu::Texture dummyHf_;
    gfx_wgpu::Texture dummyRgba8_;
    gfx_wgpu::Texture aaArtDummy_;
    wgpu::TextureView aaArtDummyView_;

    // Frame render targets
    gfx_wgpu::Texture shadowDepth_;
    gfx_wgpu::Texture hdrColor_;
    gfx_wgpu::Texture normalBuf_;
    gfx_wgpu::Texture sceneDepth_;

    // Samplers
    wgpu::Sampler heightRepeatSampler_;
    wgpu::Sampler linearClampSampler_;
    wgpu::Sampler shadowCmpSampler_;

    // Uniform & storage buffers
    gfx_wgpu::Buffer hfClassifyUbo_;
    gfx_wgpu::Buffer hfBlurUbo_;    // 4 * 256 B aligned slices
    gfx_wgpu::Buffer hfCombineUbo_;
    gfx_wgpu::Buffer skyUbo_;
    gfx_wgpu::Buffer terrainFragUbo_;
    gfx_wgpu::Buffer blobStorageBuf_;
    gfx_wgpu::Buffer blobVertUbo_;
    gfx_wgpu::Buffer blobFragUbo_;
    gfx_wgpu::Buffer spriteUbo_;
    gfx_wgpu::Buffer spriteVbo_;
    gfx_wgpu::Buffer spriteIbo_;
    gfx_wgpu::Buffer postUbo_;

    uint64_t spriteVboCap_ = 0;
    uint64_t spriteIboCap_ = 0;

    // Bind group layouts & pipelines
    wgpu::BindGroupLayout hfClassifyBgl_;
    wgpu::ComputePipeline hfClassifyPipe_;

    wgpu::BindGroupLayout hfBlurBgl_;
    wgpu::ComputePipeline hfBlurPipe_;

    wgpu::BindGroupLayout hfCombineBgl_;
    wgpu::ComputePipeline hfCombinePipe_;

    wgpu::BindGroup emptyBg_;

    wgpu::BindGroupLayout skyBgl_;
    wgpu::RenderPipeline skyPipe_;
    wgpu::BindGroup skyBg_;

    wgpu::RenderPipeline shadowPipe_;

    wgpu::BindGroupLayout terrainFragBgl_;
    wgpu::RenderPipeline terrainPipe_;
    wgpu::BindGroup terrainFragBg_;

    wgpu::BindGroupLayout blobBgl0_;
    wgpu::BindGroupLayout blobBgl1_;
    wgpu::RenderPipeline blobPipe_;
    wgpu::BindGroup blobBg0_;
    wgpu::BindGroup blobBg1_;

    wgpu::BindGroupLayout spriteBgl_;
    wgpu::RenderPipeline spritePipe_;
    wgpu::BindGroup spriteBg_;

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

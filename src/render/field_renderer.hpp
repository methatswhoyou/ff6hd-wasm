#pragma once

#include <cstdint>
#include <unordered_map>
#include <webgpu/webgpu_cpp.h>

#include "../ff6/field_geometry.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "snes_gpu_state.hpp"

namespace render {

struct FieldCamera {
    float viewProj[16] = {};
    float lightVP[16] = {};
    float eye[3] = {0.0f, 180.0f, 220.0f};
    float focalDepth = 0.85f;
};

struct FieldRenderParams {
    FieldCamera camera;
    float sunDir[3] = {-0.45f, 0.72f, 0.52f};
    float sunColor[3] = {1.18f, 1.05f, 0.88f};
    float ambientColor[3] = {0.26f, 0.31f, 0.44f};
    float fogColor[3] = {0.09f, 0.12f, 0.19f};
    float fogNear = 280.0f;
    float fogFar = 680.0f;
    float dofStrength = 1.0f;
    float bloomStrength = 0.22f;
    float blobStrength = 0.48f;
    uint32_t charBase1 = 0;
    uint32_t charBase2 = 0;
    uint32_t objTileBase1 = 0;
    uint32_t clip1X = 63;
    uint32_t clip1Y = 63;
    uint32_t clip2X = 63;
    uint32_t clip2Y = 63;
    uint32_t lightCount = 0;
    float lightPosRadius[8][4] = {};
    float lightColorIntensity[8][4] = {};
};

// 5-pass portable Core-WebGPU HD-2D Field & Towns renderer (<= 3 sampled textures per stage):
//   Pass 1: 1024x1024 Depth32Float shadow map
//   Pass 2: MRT HD-2D Geometry (hdrColor RGBA16F + normalBuf RGBA16F + sceneDepth Depth32F)
//   Pass 3: Real Phase 3 generated field_blob.{vert,frag}.wgsl contact shadows
//   Pass 4: 3D OAM Billboard Sprites (depth-tested against sceneDepth)
//   Pass 5: Tilt-shift DoF + Bloom + ACES filmic tonemap + vignette -> targetView
class FieldRenderer {
public:
    bool init(const wgpu::Device& device,
              const char* blobVertWgsl,
              const char* blobFragWgsl,
              uint32_t renderW,
              uint32_t renderH,
              wgpu::TextureFormat targetFormat);

    wgpu::RenderPipeline getOrCreatePostPipeline(const wgpu::Device& device,
                                                 wgpu::TextureFormat targetFormat);

    static FieldCamera buildObliqueCamera(float focusX, float focusY, float focusZ,
                                          uint32_t outW, uint32_t outH);

    void render(const wgpu::Device& device,
                const wgpu::Queue& queue,
                const wgpu::CommandEncoder& encoder,
                const SnesGpuState& snesGpu,
                const ff6::FieldMesh& mesh,
                const FieldRenderParams& params,
                const wgpu::TextureView& targetView,
                wgpu::TextureFormat targetFormat,
                uint32_t outW,
                uint32_t outH);

    bool isReady() const { return ready_; }
    uint64_t bindGroupCreateCount() const { return bgCreateCount_; }
    uint64_t pipelineCreateCount() const { return pipeCreateCount_; }

private:
    void ensureMeshBuffers(const wgpu::Device& device, const ff6::FieldMesh& mesh);

    bool ready_ = false;
    uint32_t renderW_ = 512u;
    uint32_t renderH_ = 448u;

    gfx_wgpu::Texture shadowDepth_;
    gfx_wgpu::Texture hdrColor_;
    gfx_wgpu::Texture normalBuf_;
    gfx_wgpu::Texture sceneDepth_;

    wgpu::Sampler shadowCmpSampler_;
    wgpu::Sampler linearSampler_;

    gfx_wgpu::Buffer geoVbo_;
    gfx_wgpu::Buffer geoIbo_;
    uint64_t geoVboCap_ = 0;
    uint64_t geoIboCap_ = 0;

    gfx_wgpu::Buffer sprVbo_;
    gfx_wgpu::Buffer sprIbo_;
    uint64_t sprVboCap_ = 0;
    uint64_t sprIboCap_ = 0;

    gfx_wgpu::Buffer blobVbo_;
    gfx_wgpu::Buffer blobIbo_;
    uint64_t blobVboCap_ = 0;
    uint64_t blobIboCap_ = 0;

    gfx_wgpu::Buffer shadowUbo_;
    gfx_wgpu::Buffer geoUbo_;
    gfx_wgpu::Buffer blobVertUbo_;
    gfx_wgpu::Buffer blobFragUbo_;
    gfx_wgpu::Buffer spriteUbo_;
    gfx_wgpu::Buffer postUbo_;

    wgpu::BindGroupLayout shadowBgl_;
    wgpu::RenderPipeline shadowPipe_;
    wgpu::BindGroup shadowBg_;

    wgpu::BindGroupLayout geoBgl_;
    wgpu::RenderPipeline geoPipe_;
    wgpu::BindGroup geoBg_;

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

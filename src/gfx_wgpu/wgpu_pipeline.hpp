#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <webgpu/webgpu_cpp.h>

#include "wgpu_resources.hpp"

namespace gfx_wgpu {

struct UniformSlice {
    uint32_t offset = 0;
    uint32_t size = 0;
    uint8_t* ptr = nullptr;
};

// Dynamic-offset UBO ring buffer (256-byte aligned slices) replacing glProgramUniform*.
class UniformRingBuffer {
public:
    static constexpr uint32_t kMinAlignment = 256u;

    static UniformRingBuffer create(const wgpu::Device& device, uint32_t capacityBytes = 4u * 1024u * 1024u);

    void resetFrame() { head_ = 0; }
    UniformSlice allocate(uint32_t byteSize);
    void flush(const wgpu::Queue& queue) const;

    const wgpu::Buffer& buffer() const { return gpuBuffer_.handle(); }
    uint32_t capacity() const { return static_cast<uint32_t>(cpuData_.size()); }
    uint32_t bytesUsed() const { return head_; }

private:
    Buffer gpuBuffer_;
    std::vector<uint8_t> cpuData_;
    uint32_t head_ = 0;
};

struct UniformField {
    uint32_t offset = 0;
    uint32_t size = 0;
};

class UniformWriter {
public:
    UniformWriter(uint8_t* basePtr, uint32_t size, const std::unordered_map<std::string, UniformField>* fields)
        : basePtr_(basePtr), size_(size), fields_(fields) {}

    void setRaw(uint32_t offset, const void* data, uint32_t bytes);
    bool setField(const std::string& name, const void* data, uint32_t bytes);
    bool setInt(const std::string& name, int32_t v) { return setField(name, &v, sizeof(v)); }
    bool setUint(const std::string& name, uint32_t v) { return setField(name, &v, sizeof(v)); }
    bool setFloat(const std::string& name, float v) { return setField(name, &v, sizeof(v)); }
    bool setVec2(const std::string& name, const float v[2]) { return setField(name, v, 8); }
    bool setVec3(const std::string& name, const float v[3]) { return setField(name, v, 12); }
    bool setVec4(const std::string& name, const float v[4]) { return setField(name, v, 16); }
    bool setMat3(const std::string& name, const float m[9]);
    bool setMat4(const std::string& name, const float m[16]) { return setField(name, m, 64); }

private:
    uint8_t* basePtr_ = nullptr;
    uint32_t size_ = 0;
    const std::unordered_map<std::string, UniformField>* fields_ = nullptr;
};

class ShaderProgram {
public:
    static ShaderProgram fromWGSL(const wgpu::Device& device, const char* wgslSource,
                                  const char* vsEntry = "vs_main",
                                  const char* fsEntry = "fs_main",
                                  const char* label = nullptr);

    static ShaderProgram fromSeparateWGSL(const wgpu::Device& device,
                                          const char* vertWgsl, const char* vertEntry,
                                          const char* fragWgsl, const char* fragEntry,
                                          const char* label = nullptr);

    static ShaderProgram fromComputeWGSL(const wgpu::Device& device, const char* compWgsl,
                                         const char* compEntry = "main",
                                         const char* label = nullptr);

    void setUniformReflection(uint32_t totalSize, std::unordered_map<std::string, UniformField> fields) {
        uniformBlockSize_ = totalSize;
        uniformFields_ = std::move(fields);
    }

    UniformWriter writeUniforms(const UniformSlice& slice) const {
        return UniformWriter(slice.ptr, slice.size, &uniformFields_);
    }

    uint32_t uniformBlockSize() const { return uniformBlockSize_; }
    const wgpu::ShaderModule& vertexModule() const { return vertModule_; }
    const wgpu::ShaderModule& fragmentModule() const { return fragModule_; }
    const wgpu::ShaderModule& computeModule() const { return compModule_; }
    const std::string& vertexEntry() const { return vsEntry_; }
    const std::string& fragmentEntry() const { return fsEntry_; }
    const std::string& computeEntry() const { return csEntry_; }
    uint64_t id() const { return id_; }

private:
    static uint64_t nextId_;
    uint64_t id_ = 0;
    wgpu::ShaderModule vertModule_;
    wgpu::ShaderModule fragModule_;
    wgpu::ShaderModule compModule_;
    std::string vsEntry_;
    std::string fsEntry_;
    std::string csEntry_;
    uint32_t uniformBlockSize_ = 0;
    std::unordered_map<std::string, UniformField> uniformFields_;
};

struct ColorTargetDesc {
    wgpu::TextureFormat format = wgpu::TextureFormat::Undefined;
    bool blendEnabled = false;
    wgpu::BlendState blend{};
    wgpu::ColorWriteMask writeMask = wgpu::ColorWriteMask::All;

    static wgpu::BlendState additiveBlend();
    static wgpu::BlendState alphaBlend();
};

struct RenderPipelineKey {
    uint64_t programId = 0;
    uint64_t layoutHash = 0;
    uint32_t colorCount = 0;
    std::array<ColorTargetDesc, Framebuffer::kMaxColorAttachments> colorTargets{};
    wgpu::TextureFormat depthFormat = wgpu::TextureFormat::Undefined;
    wgpu::CompareFunction depthCompare = wgpu::CompareFunction::Always;
    bool depthWrite = false;
    wgpu::CullMode cullMode = wgpu::CullMode::None;
    wgpu::FrontFace frontFace = wgpu::FrontFace::CCW;
    wgpu::PrimitiveTopology topology = wgpu::PrimitiveTopology::TriangleList;
    uint32_t sampleCount = 1;
};

class PipelineCache {
public:
    wgpu::RenderPipeline getOrCreateRender(
        const wgpu::Device& device,
        const ShaderProgram& program,
        const wgpu::PipelineLayout& layout,
        const RenderPipelineKey& key,
        const std::vector<wgpu::VertexBufferLayout>& vertexLayouts = {});

    wgpu::ComputePipeline getOrCreateCompute(
        const wgpu::Device& device,
        const ShaderProgram& program,
        const wgpu::PipelineLayout& layout);

    void clear() {
        renderCache_.clear();
        computeCache_.clear();
    }

private:
    std::unordered_map<uint64_t, wgpu::RenderPipeline> renderCache_;
    std::unordered_map<uint64_t, wgpu::ComputePipeline> computeCache_;
};

}  // namespace gfx_wgpu

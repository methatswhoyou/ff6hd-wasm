#include "wgpu_pipeline.hpp"

#include <cassert>
#include <cstring>

namespace gfx_wgpu {

uint64_t ShaderProgram::nextId_ = 1;

UniformRingBuffer UniformRingBuffer::create(const wgpu::Device& device, uint32_t capacityBytes) {
    UniformRingBuffer r;
    const uint32_t alignedCap = ((capacityBytes + kMinAlignment - 1u) / kMinAlignment) * kMinAlignment;
    r.cpuData_.assign(alignedCap, 0);
    r.gpuBuffer_ = Buffer::create(
        device,
        {alignedCap, wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "ff6hd_uniform_ring"});
    return r;
}

UniformSlice UniformRingBuffer::allocate(uint32_t byteSize) {
    const uint32_t aligned = ((byteSize + kMinAlignment - 1u) / kMinAlignment) * kMinAlignment;
    assert(head_ + aligned <= cpuData_.size() && "UniformRingBuffer exhausted");
    UniformSlice s{head_, byteSize, cpuData_.data() + head_};
    std::memset(s.ptr, 0, aligned);
    head_ += aligned;
    return s;
}

void UniformRingBuffer::flush(const wgpu::Queue& queue) const {
    if (head_ == 0) return;
    queue.WriteBuffer(gpuBuffer_.handle(), 0, cpuData_.data(), head_);
}

void UniformWriter::setRaw(uint32_t offset, const void* data, uint32_t bytes) {
    if (!basePtr_ || !data || offset + bytes > size_) return;
    std::memcpy(basePtr_ + offset, data, bytes);
}

bool UniformWriter::setField(const std::string& name, const void* data, uint32_t bytes) {
    if (!fields_) return false;
    auto it = fields_->find(name);
    if (it == fields_->end()) return false;
    uint32_t copyBytes = (bytes <= it->second.size) ? bytes : it->second.size;
    setRaw(it->second.offset, data, copyBytes);
    return true;
}

bool UniformWriter::setMat3(const std::string& name, const float m[9]) {
    // std140 mat3 is 3 columns padded to vec4 (48 bytes total).
    float padded[12] = {
        m[0], m[1], m[2], 0.0f,
        m[3], m[4], m[5], 0.0f,
        m[6], m[7], m[8], 0.0f,
    };
    return setField(name, padded, sizeof(padded));
}

static wgpu::ShaderModule compileModule(const wgpu::Device& device, const char* wgsl, const char* label) {
    wgpu::ShaderSourceWGSL src{};
    src.code = wgsl;
    wgpu::ShaderModuleDescriptor desc{};
    desc.nextInChain = &src;
    if (label) desc.label = label;
    return device.CreateShaderModule(&desc);
}

ShaderProgram ShaderProgram::fromWGSL(const wgpu::Device& device, const char* wgslSource,
                                      const char* vsEntry, const char* fsEntry, const char* label) {
    ShaderProgram p;
    p.id_ = nextId_++;
    auto mod = compileModule(device, wgslSource, label);
    p.vertModule_ = mod;
    p.fragModule_ = mod;
    p.vsEntry_ = vsEntry ? vsEntry : "vs_main";
    p.fsEntry_ = fsEntry ? fsEntry : "fs_main";
    return p;
}

ShaderProgram ShaderProgram::fromSeparateWGSL(const wgpu::Device& device,
                                              const char* vertWgsl, const char* vertEntry,
                                              const char* fragWgsl, const char* fragEntry,
                                              const char* label) {
    ShaderProgram p;
    p.id_ = nextId_++;
    p.vertModule_ = compileModule(device, vertWgsl, label);
    p.fragModule_ = compileModule(device, fragWgsl, label);
    p.vsEntry_ = vertEntry ? vertEntry : "main";
    p.fsEntry_ = fragEntry ? fragEntry : "main";
    return p;
}

ShaderProgram ShaderProgram::fromComputeWGSL(const wgpu::Device& device, const char* compWgsl,
                                             const char* compEntry, const char* label) {
    ShaderProgram p;
    p.id_ = nextId_++;
    p.compModule_ = compileModule(device, compWgsl, label);
    p.csEntry_ = compEntry ? compEntry : "main";
    return p;
}

wgpu::BlendState ColorTargetDesc::additiveBlend() {
    wgpu::BlendState b{};
    b.color.operation = wgpu::BlendOperation::Add;
    b.color.srcFactor = wgpu::BlendFactor::One;
    b.color.dstFactor = wgpu::BlendFactor::One;
    b.alpha.operation = wgpu::BlendOperation::Add;
    b.alpha.srcFactor = wgpu::BlendFactor::One;
    b.alpha.dstFactor = wgpu::BlendFactor::One;
    return b;
}

wgpu::BlendState ColorTargetDesc::alphaBlend() {
    wgpu::BlendState b{};
    b.color.operation = wgpu::BlendOperation::Add;
    b.color.srcFactor = wgpu::BlendFactor::SrcAlpha;
    b.color.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
    b.alpha.operation = wgpu::BlendOperation::Add;
    b.alpha.srcFactor = wgpu::BlendFactor::One;
    b.alpha.dstFactor = wgpu::BlendFactor::OneMinusSrcAlpha;
    return b;
}

static uint64_t hashCombine(uint64_t h, uint64_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}

static uint64_t hashRenderKey(const RenderPipelineKey& k) {
    uint64_t h = k.programId;
    h = hashCombine(h, k.layoutHash);
    h = hashCombine(h, k.colorCount);
    for (uint32_t i = 0; i < k.colorCount; ++i) {
        const auto& ct = k.colorTargets[i];
        h = hashCombine(h, static_cast<uint64_t>(ct.format));
        h = hashCombine(h, static_cast<uint64_t>(ct.writeMask));
        h = hashCombine(h, ct.blendEnabled ? 1ULL : 0ULL);
        if (ct.blendEnabled) {
            h = hashCombine(h, static_cast<uint64_t>(ct.blend.color.operation));
            h = hashCombine(h, static_cast<uint64_t>(ct.blend.color.srcFactor));
            h = hashCombine(h, static_cast<uint64_t>(ct.blend.color.dstFactor));
            h = hashCombine(h, static_cast<uint64_t>(ct.blend.alpha.operation));
            h = hashCombine(h, static_cast<uint64_t>(ct.blend.alpha.srcFactor));
            h = hashCombine(h, static_cast<uint64_t>(ct.blend.alpha.dstFactor));
        }
    }
    h = hashCombine(h, static_cast<uint64_t>(k.depthFormat));
    h = hashCombine(h, static_cast<uint64_t>(k.depthCompare));
    h = hashCombine(h, k.depthWrite ? 1ULL : 0ULL);
    h = hashCombine(h, static_cast<uint64_t>(k.cullMode));
    h = hashCombine(h, static_cast<uint64_t>(k.frontFace));
    h = hashCombine(h, static_cast<uint64_t>(k.topology));
    h = hashCombine(h, k.sampleCount);
    return h;
}

wgpu::RenderPipeline PipelineCache::getOrCreateRender(
    const wgpu::Device& device,
    const ShaderProgram& program,
    const wgpu::PipelineLayout& layout,
    const RenderPipelineKey& key,
    const std::vector<wgpu::VertexBufferLayout>& vertexLayouts) {
    const uint64_t hash = hashRenderKey(key);
    auto it = renderCache_.find(hash);
    if (it != renderCache_.end()) return it->second;

    std::array<wgpu::ColorTargetState, Framebuffer::kMaxColorAttachments> targets{};
    std::array<wgpu::BlendState, Framebuffer::kMaxColorAttachments> blends{};
    for (uint32_t i = 0; i < key.colorCount; ++i) {
        targets[i].format = key.colorTargets[i].format;
        targets[i].writeMask = key.colorTargets[i].writeMask;
        if (key.colorTargets[i].blendEnabled) {
            blends[i] = key.colorTargets[i].blend;
            targets[i].blend = &blends[i];
        }
    }

    wgpu::FragmentState frag{};
    frag.module = program.fragmentModule();
    frag.entryPoint = program.fragmentEntry().c_str();
    frag.targetCount = key.colorCount;
    frag.targets = key.colorCount ? targets.data() : nullptr;

    wgpu::DepthStencilState depth{};
    if (key.depthFormat != wgpu::TextureFormat::Undefined) {
        depth.format = key.depthFormat;
        depth.depthWriteEnabled = key.depthWrite ? wgpu::OptionalBool::True : wgpu::OptionalBool::False;
        depth.depthCompare = key.depthCompare;
    }

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = layout;
    rpd.vertex.module = program.vertexModule();
    rpd.vertex.entryPoint = program.vertexEntry().c_str();
    rpd.vertex.bufferCount = vertexLayouts.size();
    rpd.vertex.buffers = vertexLayouts.empty() ? nullptr : vertexLayouts.data();
    rpd.fragment = &frag;
    rpd.primitive.topology = key.topology;
    rpd.primitive.frontFace = key.frontFace;
    rpd.primitive.cullMode = key.cullMode;
    rpd.multisample.count = key.sampleCount;
    rpd.depthStencil = (key.depthFormat != wgpu::TextureFormat::Undefined) ? &depth : nullptr;

    wgpu::RenderPipeline pipe = device.CreateRenderPipeline(&rpd);
    renderCache_.emplace(hash, pipe);
    return pipe;
}

wgpu::ComputePipeline PipelineCache::getOrCreateCompute(
    const wgpu::Device& device,
    const ShaderProgram& program,
    const wgpu::PipelineLayout& layout) {
    const uint64_t hash = hashCombine(program.id(), reinterpret_cast<uint64_t>(layout.Get()));
    auto it = computeCache_.find(hash);
    if (it != computeCache_.end()) return it->second;

    wgpu::ComputePipelineDescriptor cpd{};
    cpd.layout = layout;
    cpd.compute.module = program.computeModule();
    cpd.compute.entryPoint = program.computeEntry().c_str();
    wgpu::ComputePipeline pipe = device.CreateComputePipeline(&cpd);
    computeCache_.emplace(hash, pipe);
    return pipe;
}

}  // namespace gfx_wgpu

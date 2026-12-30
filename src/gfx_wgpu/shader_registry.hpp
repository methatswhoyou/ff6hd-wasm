#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include "wgpu_pipeline.hpp"

namespace gfx_wgpu {

enum class BindingKind : uint8_t {
    UniformBuffer,
    StorageBuffer,
    Texture,
    Sampler,
    ComparisonSampler,
    StorageTexture,
};

struct UniformFieldEntry {
    const char* name;
    uint32_t offset;
    uint32_t size;
};

struct BindingReflection {
    const char* name;
    uint32_t group;
    uint32_t binding;
    int32_t glOriginalBinding;
    BindingKind kind;
    const char* detail;
};

struct ShaderReflection {
    const char* name;
    const char* stage;
    const char* wgslPath;
    uint32_t uniformBlockSize;
    const UniformFieldEntry* uniforms;
    uint32_t uniformCount;
    const BindingReflection* bindings;
    uint32_t bindingCount;
};

const ShaderReflection* findShaderReflection(const char* name);
const ShaderReflection* allShaderReflections(uint32_t* outCount);
uint32_t shaderRegistryCount();

// Converts a ShaderReflection's flat uniform table into the map expected by ShaderProgram::setUniformReflection.
std::unordered_map<std::string, UniformField> buildUniformFieldMap(const ShaderReflection& refl);

}  // namespace gfx_wgpu

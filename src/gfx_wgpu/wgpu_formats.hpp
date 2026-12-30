#pragma once

#include <cstdint>
#include <webgpu/webgpu_cpp.h>

namespace gfx_wgpu {

enum class GlFormat : uint32_t {
    RGBA8,
    SRGB8_ALPHA8,
    RGBA16F,
    RGBA32F,
    RGBA32I,
    RG8,
    RG16F,
    RG32F,
    R8,
    R16F,
    R32F,
    R16UI,
    R32UI,
    DEPTH24_STENCIL8,
    DEPTH24,
    DEPTH32F,
};

struct FormatInfo {
    wgpu::TextureFormat wgpuFormat = wgpu::TextureFormat::Undefined;
    uint32_t bytesPerPixel = 4;
    bool isDepth = false;
    bool isStencil = false;
    bool isUint = false;
    bool isSint = false;
    bool isFloat = false;
    bool promoted = false;
    const char* wgslStorageFormatName = "";
};

// Resolves a GL internal format to a universally supported core WebGPU format.
// When forStorageTexture is true, non-core storage formats are promoted:
//   R16F  -> RGBA16Float
//   RG16F -> RGBA16Float
//   RG8   -> RGBA8Unorm
//   R16UI -> R32Uint
FormatInfo resolveFormat(GlFormat glFmt, bool forStorageTexture = false);

// Helper returning the WebGPU TextureSampleType for binding a texture in a shader.
wgpu::TextureSampleType sampleTypeForFormat(wgpu::TextureFormat fmt, bool filterable = true);

// Helper returning true if the format supports linear filtering by default in core WebGPU.
bool isFilterableFormat(wgpu::TextureFormat fmt);

}  // namespace gfx_wgpu

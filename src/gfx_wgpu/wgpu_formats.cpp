#include "wgpu_formats.hpp"

namespace gfx_wgpu {

FormatInfo resolveFormat(GlFormat glFmt, bool forStorageTexture) {
    switch (glFmt) {
        case GlFormat::RGBA8:
            return {wgpu::TextureFormat::RGBA8Unorm, 4, false, false, false, false, false, false, "rgba8unorm"};
        case GlFormat::SRGB8_ALPHA8:
            if (forStorageTexture) {
                // sRGB formats cannot be used as storage textures in WebGPU.
                return {wgpu::TextureFormat::RGBA8Unorm, 4, false, false, false, false, false, true, "rgba8unorm"};
            }
            return {wgpu::TextureFormat::RGBA8UnormSrgb, 4, false, false, false, false, false, false, ""};
        case GlFormat::RGBA16F:
            return {wgpu::TextureFormat::RGBA16Float, 8, false, false, false, false, true, false, "rgba16float"};
        case GlFormat::RGBA32F:
            return {wgpu::TextureFormat::RGBA32Float, 16, false, false, false, false, true, false, "rgba32float"};
        case GlFormat::RGBA32I:
            return {wgpu::TextureFormat::RGBA32Sint, 16, false, false, false, true, false, false, "rgba32sint"};
        case GlFormat::RG8:
            if (forStorageTexture) {
                return {wgpu::TextureFormat::RGBA8Unorm, 4, false, false, false, false, false, true, "rgba8unorm"};
            }
            return {wgpu::TextureFormat::RG8Unorm, 2, false, false, false, false, false, false, ""};
        case GlFormat::RG16F:
            if (forStorageTexture) {
                return {wgpu::TextureFormat::RGBA16Float, 8, false, false, false, false, true, true, "rgba16float"};
            }
            return {wgpu::TextureFormat::RG16Float, 4, false, false, false, false, true, false, ""};
        case GlFormat::RG32F:
            return {wgpu::TextureFormat::RG32Float, 8, false, false, false, false, true, false, "rg32float"};
        case GlFormat::R8:
            if (forStorageTexture) {
                return {wgpu::TextureFormat::RGBA8Unorm, 4, false, false, false, false, false, true, "rgba8unorm"};
            }
            return {wgpu::TextureFormat::R8Unorm, 1, false, false, false, false, false, false, ""};
        case GlFormat::R16F:
            if (forStorageTexture) {
                return {wgpu::TextureFormat::RGBA16Float, 8, false, false, false, false, true, true, "rgba16float"};
            }
            return {wgpu::TextureFormat::R16Float, 2, false, false, false, false, true, false, ""};
        case GlFormat::R32F:
            return {wgpu::TextureFormat::R32Float, 4, false, false, false, false, true, false, "r32float"};
        case GlFormat::R16UI:
            if (forStorageTexture) {
                return {wgpu::TextureFormat::R32Uint, 4, false, false, true, false, false, true, "r32uint"};
            }
            return {wgpu::TextureFormat::R16Uint, 2, false, false, true, false, false, false, ""};
        case GlFormat::R32UI:
            return {wgpu::TextureFormat::R32Uint, 4, false, false, true, false, false, false, "r32uint"};
        case GlFormat::DEPTH24_STENCIL8:
            return {wgpu::TextureFormat::Depth24PlusStencil8, 4, true, true, false, false, false, false, ""};
        case GlFormat::DEPTH24:
            return {wgpu::TextureFormat::Depth24Plus, 4, true, false, false, false, false, false, ""};
        case GlFormat::DEPTH32F:
            return {wgpu::TextureFormat::Depth32Float, 4, true, false, false, false, true, false, ""};
    }
    return {};
}

bool isFilterableFormat(wgpu::TextureFormat fmt) {
    switch (fmt) {
        case wgpu::TextureFormat::R32Float:
        case wgpu::TextureFormat::RG32Float:
        case wgpu::TextureFormat::RGBA32Float:
        case wgpu::TextureFormat::R16Uint:
        case wgpu::TextureFormat::R32Uint:
        case wgpu::TextureFormat::RGBA32Sint:
        case wgpu::TextureFormat::Depth24Plus:
        case wgpu::TextureFormat::Depth24PlusStencil8:
        case wgpu::TextureFormat::Depth32Float:
            return false;
        default:
            return true;
    }
}

wgpu::TextureSampleType sampleTypeForFormat(wgpu::TextureFormat fmt, bool filterable) {
    switch (fmt) {
        case wgpu::TextureFormat::Depth24Plus:
        case wgpu::TextureFormat::Depth24PlusStencil8:
        case wgpu::TextureFormat::Depth32Float:
            return wgpu::TextureSampleType::Depth;
        case wgpu::TextureFormat::R16Uint:
        case wgpu::TextureFormat::R32Uint:
            return wgpu::TextureSampleType::Uint;
        case wgpu::TextureFormat::RGBA32Sint:
            return wgpu::TextureSampleType::Sint;
        default:
            return (filterable && isFilterableFormat(fmt))
                       ? wgpu::TextureSampleType::Float
                       : wgpu::TextureSampleType::UnfilterableFloat;
    }
}

}  // namespace gfx_wgpu

#include "snes_gpu_state.hpp"

namespace render {

void SnesGpuState::init(const wgpu::Device& device) {
    snesMemory_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = emu::FrameSnapshot::kSnesMemW,
                    .height = emu::FrameSnapshot::kSnesMemH,
                    .format = gfx_wgpu::GlFormat::R16UI,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = true,
                    .label = "uSnesMemory",
                });

    cgram_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = 256u,
                    .height = 1u,
                    .format = gfx_wgpu::GlFormat::R16UI,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = true,
                    .label = "uCgram",
                });

    oam_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = 256u,
                    .height = 1u,
                    .format = gfx_wgpu::GlFormat::R16UI,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = true,
                    .label = "uOam",
                });

    oamHi_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = 32u,
                    .height = 1u,
                    .format = gfx_wgpu::GlFormat::R16UI,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = true,
                    .label = "uOamHi",
                });

    composite_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = 256u,
                    .height = 224u,
                    .format = gfx_wgpu::GlFormat::RGBA8,
                    .sampled = true,
                    .copySrc = true,
                    .copyDst = true,
                    .label = "uComposite",
                });

    uiOverlay_ = gfx_wgpu::Texture::create(
        device, gfx_wgpu::TextureDesc{
                    .width = 256u,
                    .height = 224u,
                    .format = gfx_wgpu::GlFormat::RGBA8,
                    .sampled = true,
                    .copySrc = false,
                    .copyDst = true,
                    .label = "uUiOverlay",
                });
}

void SnesGpuState::upload(const wgpu::Queue& queue, const emu::FrameSnapshot& snap) const {
    snesMemory_.upload2D(queue, snap.snesMemory.data(), 2u, 0, 0);
    cgram_.upload2D(queue, snap.cgram.data(), 2u, 0, 0);
    oam_.upload2D(queue, snap.oam.data(), 2u, 0, 0);
    oamHi_.upload2D(queue, snap.oamHi.data(), 2u, 0, 0);
    composite_.upload2D(queue, snap.compositeRgba.data(), 4u, 0, 0);
    uiOverlay_.upload2D(queue, snap.uiOverlayRgba.data(), 4u, 0, 0);
}

}  // namespace render

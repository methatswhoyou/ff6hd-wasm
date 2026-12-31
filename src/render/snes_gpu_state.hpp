#pragma once

#include "../emu/snes_emulator.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"

namespace render {

// Owns the 5 WebGPU textures matching extracted/shaders/common/snes.glsl and flat2d.frag.
class SnesGpuState {
public:
    void init(const wgpu::Device& device);
    void upload(const wgpu::Queue& queue, const emu::FrameSnapshot& snap) const;

    const gfx_wgpu::Texture& snesMemory() const { return snesMemory_; }
    const gfx_wgpu::Texture& cgram() const { return cgram_; }
    const gfx_wgpu::Texture& oam() const { return oam_; }
    const gfx_wgpu::Texture& oamHi() const { return oamHi_; }
    const gfx_wgpu::Texture& composite() const { return composite_; }
    const gfx_wgpu::Texture& uiOverlay() const { return uiOverlay_; }

private:
    gfx_wgpu::Texture snesMemory_;
    gfx_wgpu::Texture cgram_;
    gfx_wgpu::Texture oam_;
    gfx_wgpu::Texture oamHi_;
    gfx_wgpu::Texture composite_;
    gfx_wgpu::Texture uiOverlay_;
};

}  // namespace render

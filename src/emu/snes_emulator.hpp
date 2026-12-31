#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct Snes;
struct Ppu;

namespace emu {

// 1:1 with LakeSnes snes_setButtonState / input.c bit indices.
enum class Button : int {
    B = 0,
    Y = 1,
    Select = 2,
    Start = 3,
    Up = 4,
    Down = 5,
    Left = 6,
    Right = 7,
    A = 8,
    X = 9,
    L = 10,
    R = 11,
};

// Packed GPU-ready SNES state snapshot matching extracted/shaders/common/snes.glsl.
struct FrameSnapshot {
    static constexpr uint32_t kSnesMemW = 256u;
    static constexpr uint32_t kSnesMemH = 624u;  // 128 VRAM + 256 WRAM + 240 scanline regs

    std::array<uint16_t, kSnesMemW * kSnesMemH> snesMemory{};
    std::array<uint16_t, 256u> cgram{};
    std::array<uint16_t, 256u> oam{};
    std::array<uint16_t, 32u> oamHi{};
    std::array<uint8_t, 256u * 224u * 4u> compositeRgba{};
    std::array<uint8_t, 256u * 224u * 4u> uiOverlayRgba{};

    uint32_t frameNumber = 0;
    uint8_t ppuModeMid = 0;
    uint8_t brightnessMid = 0;
    uint32_t scanlinesCaptured = 0;
};

class Emulator {
public:
    Emulator() = default;
    ~Emulator();

    Emulator(const Emulator&) = delete;
    Emulator& operator=(const Emulator&) = delete;

    bool init();
    void shutdown();

    bool loadRom(const uint8_t* data, size_t size);
    void reset(bool hard = true);
    void setButton(Button btn, bool pressed, int player = 1);

    // Advances 1 NTSC frame (~60 Hz), populating outSnap and 800 stereo frames (48000 Hz) in outAudioStereo.
    void runFrame(FrameSnapshot& outSnap, std::vector<int16_t>& outAudioStereo);

    std::vector<uint8_t> saveBattery() const;
    bool loadBattery(const uint8_t* data, size_t size);

    std::vector<uint8_t> saveState() const;
    bool loadState(const uint8_t* data, size_t size);

    bool isLoaded() const { return loaded_; }
    const std::string& romTitle() const { return romTitle_; }
    uint32_t romCrc32() const { return romCrc32_; }

private:
    static void onPpuLine(Ppu* ppu, int line, void* user);
    void captureLine(Ppu* ppu, int line);

    Snes* snes_ = nullptr;
    FrameSnapshot* activeSnap_ = nullptr;
    std::array<uint8_t, 256u * 224u> uiMask_{};
    bool loaded_ = false;
    bool lastEvenFrame_ = true;
    uint32_t frameCount_ = 0;
    std::string romTitle_;
    uint32_t romCrc32_ = 0;
};

}  // namespace emu

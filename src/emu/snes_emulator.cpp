#include "snes_emulator.hpp"

extern "C" {
#include "../../third_party/LakeSnes/snes/ppu.h"
#include "../../third_party/LakeSnes/snes/snes.h"
}

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace emu {

namespace {

uint32_t computeCrc32(const uint8_t* data, size_t size) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

std::string extractRomTitle(const uint8_t* data, size_t size) {
    // Check HiROM header first (0xFFC0), then LoROM (0x7FC0), with optional 512B copier header.
    const size_t candidates[] = {0xFFC0u, 0x101C0u, 0x7FC0u, 0x81C0u};
    for (size_t off : candidates) {
        if (size < off + 0x20u) continue;
        // Verify checksum complement sanity or printable ASCII title
        const uint16_t comp = static_cast<uint16_t>(data[off + 0x1Cu] | (data[off + 0x1Du] << 8));
        const uint16_t sum = static_cast<uint16_t>(data[off + 0x1Eu] | (data[off + 0x1Fu] << 8));
        if (static_cast<uint16_t>(comp + sum) == 0xFFFFu) {
            std::string title;
            title.reserve(21);
            for (size_t i = 0; i < 21; ++i) {
                const uint8_t c = data[off + i];
                title.push_back((c >= 0x20u && c < 0x7Fu) ? static_cast<char>(c) : ' ');
            }
            while (!title.empty() && title.back() == ' ') title.pop_back();
            return title;
        }
    }
    return "UNKNOWN";
}

inline void writeLineReg(FrameSnapshot& snap, int line, int col, int32_t val) {
    const uint32_t u = static_cast<uint32_t>(val);
    const size_t base = static_cast<size_t>(384 + line) * FrameSnapshot::kSnesMemW + static_cast<size_t>(col * 2);
    snap.snesMemory[base + 0u] = static_cast<uint16_t>(u & 0xFFFFu);
    snap.snesMemory[base + 1u] = static_cast<uint16_t>((u >> 16) & 0xFFFFu);
}

}  // namespace

Emulator::~Emulator() {
    shutdown();
}

bool Emulator::init() {
    shutdown();
    snes_ = snes_init();
    if (!snes_) {
        std::fprintf(stderr, "[emu] snes_init failed\n");
        return false;
    }
    snes_setPixelFormat(snes_, pixelFormatXRGB);
    snes_->ppu->lineCallback = &Emulator::onPpuLine;
    snes_->ppu->lineCallbackUser = this;
    return true;
}

void Emulator::shutdown() {
    if (snes_) {
        snes_->ppu->lineCallback = nullptr;
        snes_->ppu->lineCallbackUser = nullptr;
        snes_free(snes_);
        snes_ = nullptr;
    }
    loaded_ = false;
    activeSnap_ = nullptr;
}

bool Emulator::loadRom(const uint8_t* data, size_t size) {
    if (!snes_ && !init()) return false;
    if (!data || size < 0x8000u) return false;

    const bool ok = snes_loadRom(snes_, data, static_cast<int>(size));
    if (!ok) {
        std::fprintf(stderr, "[emu] LakeSnes rejected ROM (%zu bytes)\n", size);
        loaded_ = false;
        return false;
    }
    snes_reset(snes_, true);
    snes_->ppu->lineCallback = &Emulator::onPpuLine;
    snes_->ppu->lineCallbackUser = this;
    loaded_ = true;
    frameCount_ = 0;
    romTitle_ = extractRomTitle(data, size);
    romCrc32_ = computeCrc32(data, size);
    return true;
}

void Emulator::reset(bool hard) {
    if (snes_) {
        snes_reset(snes_, hard);
        frameCount_ = 0;
    }
}

void Emulator::setButton(Button btn, bool pressed, int player) {
    if (!snes_) return;
    snes_setButtonState(snes_, player, static_cast<int>(btn), pressed);
}

void Emulator::onPpuLine(Ppu* ppu, int line, void* user) {
    if (user) {
        static_cast<Emulator*>(user)->captureLine(ppu, line);
    }
}

void Emulator::captureLine(Ppu* ppu, int line) {
    if (!activeSnap_ || line < 0 || line >= 240) return;
    FrameSnapshot& snap = *activeSnap_;

    if (line == 1) {
        lastEvenFrame_ = ppu->evenFrame;
    }
    if (line == 112) {
        snap.ppuModeMid = ppu->mode;
        snap.brightnessMid = ppu->brightness;
    }
    ++snap.scanlinesCaptured;

    // col 0..7: BG0..BG3 hScroll, vScroll
    for (int i = 0; i < 4; ++i) {
        writeLineReg(snap, line, i * 2 + 0, ppu->bgLayer[i].hScroll);
        writeLineReg(snap, line, i * 2 + 1, ppu->bgLayer[i].vScroll);
    }
    // col 8..10: mode, brightness, forcedBlank
    writeLineReg(snap, line, 8, ppu->mode);
    writeLineReg(snap, line, 9, ppu->brightness);
    writeLineReg(snap, line, 10, ppu->forcedBlank ? 1 : 0);

    // col 11..14: tilemapAdr[0..3], col 15..18: tileAdr[0..3]
    for (int i = 0; i < 4; ++i) {
        writeLineReg(snap, line, 11 + i, ppu->bgLayer[i].tilemapAdr);
        writeLineReg(snap, line, 15 + i, ppu->bgLayer[i].tileAdr);
    }

    // col 19: bigTiles (0..3), tilemapWider (4..7), tilemapHigher (8..11)
    int32_t flags = 0;
    for (int i = 0; i < 4; ++i) {
        if (ppu->bgLayer[i].bigTiles) flags |= (1 << i);
        if (ppu->bgLayer[i].tilemapWider) flags |= (1 << (4 + i));
        if (ppu->bgLayer[i].tilemapHigher) flags |= (1 << (8 + i));
    }
    writeLineReg(snap, line, 19, flags);

    // col 20: mainScreenEnabled (0..4), subScreenEnabled (8..12)
    int32_t enables = 0;
    for (int i = 0; i < 5; ++i) {
        if (ppu->layer[i].mainScreenEnabled) enables |= (1 << i);
        if (ppu->layer[i].subScreenEnabled) enables |= (1 << (8 + i));
    }
    writeLineReg(snap, line, 20, enables);

    // col 21: objTileAdr1 | (objTileAdr2 << 16)
    writeLineReg(snap, line, 21, static_cast<int32_t>(ppu->objTileAdr1 | (static_cast<uint32_t>(ppu->objTileAdr2) << 16)));

    // col 22: fixedColor BGR555
    const int32_t fixedBgr = (ppu->fixedColorR & 31) | ((ppu->fixedColorG & 31) << 5) | ((ppu->fixedColorB & 31) << 10);
    writeLineReg(snap, line, 22, fixedBgr);

    // col 23: color math control flags (bit 6=half, bit 7=subtract, bit 8=addSubscreen)
    int32_t math = 0;
    for (int i = 0; i < 6; ++i) {
        if (ppu->mathEnabled[i]) math |= (1 << i);
    }
    if (ppu->halfColor) math |= (1 << 6);
    if (ppu->subtractColor) math |= (1 << 7);
    if (ppu->addSubscreen) math |= (1 << 8);
    writeLineReg(snap, line, 23, math);

    // col 24..31: Mode 7 matrix A, B, C, D, X, Y, H, V
    for (int i = 0; i < 8; ++i) {
        writeLineReg(snap, line, 24 + i, static_cast<int32_t>(ppu->m7matrix[i]));
    }
}

void Emulator::runFrame(FrameSnapshot& outSnap, std::vector<int16_t>& outAudioStereo) {
    if (!snes_ || !loaded_) return;

    outSnap.scanlinesCaptured = 0;
    outSnap.ppuModeMid = 0;
    outSnap.brightnessMid = 0;
    activeSnap_ = &outSnap;

    snes_runFrame(snes_);
    activeSnap_ = nullptr;

    // Rows 0..127: VRAM (0x8000 uint16 words)
    std::memcpy(outSnap.snesMemory.data(), snes_->ppu->vram, 0x8000u * sizeof(uint16_t));
    // Rows 128..383: WRAM (0x20000 bytes as 0x10000 uint16 words)
    std::memcpy(outSnap.snesMemory.data() + 0x8000u, snes_->ram, 0x20000u);

    // CGRAM (256 uint16), OAM (256 uint16), OAM Hi (32 uint16 unpacked from highOam bytes)
    std::memcpy(outSnap.cgram.data(), snes_->ppu->cgram, 256u * sizeof(uint16_t));
    std::memcpy(outSnap.oam.data(), snes_->ppu->oam, 256u * sizeof(uint16_t));
    for (size_t i = 0; i < 32u; ++i) {
        outSnap.oamHi[i] = snes_->ppu->highOam[i];
    }

    // Extract 256x224 RGBA8 composite framebuffer from the exact half just rendered.
    const int baseRow = lastEvenFrame_ ? 0 : 239;
    const uint8_t* pb = snes_->ppu->pixelBuffer;
    uint8_t* dst = outSnap.compositeRgba.data();
    for (int y = 0; y < 224; ++y) {
        const uint8_t* row = pb + static_cast<size_t>(baseRow + y) * 2048u;
        for (int x = 0; x < 256; ++x) {
            const uint8_t b = row[x * 8 + 4];
            const uint8_t g = row[x * 8 + 5];
            const uint8_t r = row[x * 8 + 6];
            const size_t di = (static_cast<size_t>(y) * 256u + static_cast<size_t>(x)) * 4u;
            dst[di + 0u] = r;
            dst[di + 1u] = g;
            dst[di + 2u] = b;
            dst[di + 3u] = 255u;
        }
    }

    // Audio: 800 stereo frames per 60 Hz frame at 48000 Hz
    outAudioStereo.resize(800u * 2u);
    snes_setSamples(snes_, outAudioStereo.data(), 800);

    outSnap.frameNumber = frameCount_++;
}

std::vector<uint8_t> Emulator::saveBattery() const {
    if (!snes_ || !loaded_) return {};
    const int sz = snes_saveBattery(snes_, nullptr);
    if (sz <= 0) return {};
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    snes_saveBattery(snes_, buf.data());
    return buf;
}

bool Emulator::loadBattery(const uint8_t* data, size_t size) {
    if (!snes_ || !loaded_ || !data || size == 0) return false;
    return snes_loadBattery(snes_, const_cast<uint8_t*>(data), static_cast<int>(size));
}

std::vector<uint8_t> Emulator::saveState() const {
    if (!snes_ || !loaded_) return {};
    const int sz = snes_saveState(snes_, nullptr);
    if (sz <= 0) return {};
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    snes_saveState(snes_, buf.data());
    return buf;
}

bool Emulator::loadState(const uint8_t* data, size_t size) {
    if (!snes_ || !loaded_ || !data || size == 0) return false;
    return snes_loadState(snes_, const_cast<uint8_t*>(data), static_cast<int>(size));
}

}  // namespace emu

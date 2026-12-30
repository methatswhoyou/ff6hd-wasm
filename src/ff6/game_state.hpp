#pragma once

#include <cstdint>
#include <vector>

#include "../emu/snes_emulator.hpp"

namespace ff6 {

enum class SceneMode : uint8_t {
    Flat2D,
    Opening,
    Field,
    World,
    Battle,
};

struct OamSpriteInfo {
    int16_t screenX = 0;
    int16_t screenY = 0;
    uint16_t tile = 0;
    uint8_t palette = 0;
    uint8_t priority = 0;
    bool hflip = false;
    bool vflip = false;
    bool large = false;
};

struct FieldMapState {
    SceneMode mode = SceneMode::Flat2D;
    uint16_t mapId = 0;

    uint32_t bg1ClipX = 63u;
    uint32_t bg1ClipY = 63u;
    uint32_t bg2ClipX = 63u;
    uint32_t bg2ClipY = 63u;
    uint32_t bg3ClipX = 63u;
    uint32_t bg3ClipY = 63u;

    uint32_t charBase1 = 0u;
    uint32_t charBase2 = 0u;
    uint32_t charBase3 = 0u;
    uint32_t objTileBase1 = 0u;
    uint32_t objTileBase2 = 0u;

    int32_t scrollX1 = 0;
    int32_t scrollY1 = 0;
    int32_t scrollX2 = 0;
    int32_t scrollY2 = 0;
    int32_t scrollX3 = 0;
    int32_t scrollY3 = 0;

    uint8_t partyTileX = 0;
    uint8_t partyTileY = 0;
    uint8_t ppuMode = 0;
    uint8_t brightness = 0;
    bool hasValidBg1 = false;
    bool hasValidBg2 = false;

    std::vector<OamSpriteInfo> sprites;
};

// Direct CPU-side mirrors of extracted/shaders/common/snes.glsl accessors.
uint16_t vramWord(const emu::FrameSnapshot& snap, uint32_t wordAddr);
uint8_t wramByte(const emu::FrameSnapshot& snap, uint32_t off);
uint16_t wramWord(const emu::FrameSnapshot& snap, uint32_t off);
int32_t lineReg(const emu::FrameSnapshot& snap, int line, int col);

// Extracts active scene mode, map metadata, scroll registers, and visible OAM sprites.
FieldMapState extractFieldMapState(const emu::FrameSnapshot& snap);

}  // namespace ff6

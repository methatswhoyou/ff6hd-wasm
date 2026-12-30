#pragma once

#include <cstdint>
#include <vector>

#include "game_state.hpp"

namespace ff6 {

struct BattleActor {
    float worldPos[3] = {0.0f, 0.0f, 0.0f};
    float width = 22.0f;
    float height = 26.0f;
    int16_t screenX = 0;
    int16_t screenY = 0;
    uint16_t tile = 0;
    uint8_t palette = 0;
    bool hflip = false;
    bool vflip = false;
    bool large = true;
    bool isParty = false;
};

struct BattlePointLight {
    float posRadius[4] = {0.0f, 20.0f, 0.0f, 90.0f};
    float colorIntensity[4] = {1.0f, 0.8f, 0.5f, 1.5f};
};

struct BattleSpellState {
    bool active = false;
    int32_t kind = 11;    // 11 = Thunder arc, 10 = Blizzard 3D shards, 9 = Fire pillar, 5 = motes
    int32_t style = 0;
    float centerPx[2] = {78.0f, 92.0f};
    float footPx[2] = {78.0f, 114.0f};
    float floorPx[2] = {78.0f, 114.0f};
    float sourcePx[2] = {196.0f, 92.0f};
    float anchorWorld[3] = {-56.0f, 12.0f, 8.0f};
    float groundWorld[3] = {-56.0f, 0.0f, 8.0f};
    float color[3] = {0.55f, 0.82f, 1.0f};
    float time = 0.0f;
    float frame = 18.0f;
    float power = 1.0f;
    float size = 1.0f;
    float seed = 1.0f;
    bool frostActive = false;
};

struct BattleSceneState {
    bool isBattleMode = false;
    uint8_t battleBgId = 0;
    uint16_t formationId = 0;
    int32_t fieldTop = 8;
    int32_t fieldBottom = 152;
    int32_t horizonRow = 74;

    uint32_t bg1TilemapAdr = 0;
    uint32_t bg1CharBase = 0;
    uint32_t bg2TilemapAdr = 0;
    uint32_t bg2CharBase = 0;
    uint32_t bg3TilemapAdr = 0;
    uint32_t bg3CharBase = 0;
    uint32_t objTileBase1 = 0;

    int32_t bg2ScrollX = 0;
    int32_t bg2ScrollY = 0;

    std::vector<BattleActor> actors;
    std::vector<BattlePointLight> lights;
    BattleSpellState spell;
};

// Extracts active battle background metadata, PPU bases, and 3D stage actors from FrameSnapshot.
BattleSceneState extractBattleState(const emu::FrameSnapshot& snap, const FieldMapState& fieldState);

}  // namespace ff6

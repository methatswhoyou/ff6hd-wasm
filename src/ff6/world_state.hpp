#pragma once

#include <array>
#include <cstdint>

#include "game_state.hpp"

namespace ff6 {

enum class WorldVehicle : uint8_t {
    Foot = 0,
    Chocobo = 1,
    Airship = 2,
};

struct WorldMapState {
    uint8_t worldId = 0;  // 0 = World of Balance, 1 = World of Ruin, 2 = Serpent Trench
    WorldVehicle vehicle = WorldVehicle::Foot;
    float worldX = 2048.0f;
    float worldZ = 2048.0f;
    float yawRad = 0.0f;
    float altitude = 0.0f;

    int16_t m7a = 0;
    int16_t m7b = 0;
    int16_t m7c = 0;
    int16_t m7d = 0;
    int16_t m7x = 0;
    int16_t m7y = 0;
    int16_t m7h = 0;
    int16_t m7v = 0;

    uint64_t mapSignature = 0;
    bool isWorldMode = false;
};

struct WorldLutData {
    // 256x8 R16UI matching extracted/shaders/world/world.glsl
    std::array<uint16_t, 256u * 8u> lut{};
    // 256x256 R16UI: 16x16 grid of 16x16 pixel materials
    std::array<uint16_t, 256u * 256u> mat{};

    uint32_t waterTiles = 0;
    uint32_t groundTiles = 0;
    uint32_t rockTiles = 0;
    uint32_t canopyTiles = 0;
};

// Extracts Mode 7 overworld parameters, world coordinates, vehicle mode, and map hash.
WorldMapState extractWorldMapState(const emu::FrameSnapshot& snap, const FieldMapState& fieldState);

// Classifies CGRAM colors and Mode 7 tiles (WRAM 0x6F50 + VRAM) into uLut (256x8) and uMat (256x256).
void buildWorldLut(const emu::FrameSnapshot& snap, WorldLutData& out);

}  // namespace ff6

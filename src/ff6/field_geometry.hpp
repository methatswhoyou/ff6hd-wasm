#pragma once

#include <cstdint>
#include <vector>

#include "../emu/snes_emulator.hpp"
#include "field_tiles.hpp"
#include "game_state.hpp"

namespace ff6 {

struct FieldVertex {
    float x, y, z;
    float u, v;
    float nx, ny, nz;
    float ao;
    float mode;  // 0=BG1, 1=BG2, 2=roof/cliff cap, 3=tree/prop canopy, 4=water
};

struct SpriteVertex {
    float x, y, z;
    float u, v;
    float tile;
    float pal;
    float flags;  // bit0=hflip, bit1=vflip, bit2=large
};

// Matches generated/wgsl/field_blob.vert.wgsl vertex layout (20 bytes).
struct BlobVertex {
    float x, y, z;
    float lx, ly;
};

struct FieldPointLight {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float radius = 72.0f;
    float r = 1.0f;
    float g = 0.68f;
    float b = 0.28f;
    float intensity = 1.15f;
};

struct FieldMesh {
    std::vector<FieldVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<SpriteVertex> spriteVerts;
    std::vector<uint32_t> spriteIndices;
    std::vector<BlobVertex> blobVerts;
    std::vector<uint32_t> blobIndices;
    std::vector<FieldPointLight> lights;

    uint32_t floorQuads = 0;
    uint32_t extrudedQuads = 0;
    uint32_t spriteCount = 0;
    float focusWorld[3] = {128.0f, 0.0f, 112.0f};

    void clear() {
        vertices.clear();
        indices.clear();
        spriteVerts.clear();
        spriteIndices.clear();
        blobVerts.clear();
        blobIndices.clear();
        lights.clear();
        floorQuads = 0;
        extrudedQuads = 0;
        spriteCount = 0;
    }
};

class FieldGeometryBuilder {
public:
    void build(const emu::FrameSnapshot& snap,
               const FieldMapState& state,
               const FieldTileDatabase& db,
               FieldMesh& out) const;
};

}  // namespace ff6

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "../emu/snes_emulator.hpp"

namespace ff6 {

enum class TileRole : uint8_t {
    Unknown,
    Floor,
    Ground,
    Water,
    Stairs,
    Wall,
    Cliff,
    Roof,
    Railing,
    Prop,
    Tree,
    Void,
    Window,
};

struct TileClassification {
    TileRole role = TileRole::Unknown;
    float extrudeHeight = 0.0f;
    uint8_t heightHint = 0;
    bool solid = false;
    bool castShadow = false;
    bool emissive = false;
};

struct TerraceRegion {
    std::vector<uint16_t> mapIds;
    std::string kind;
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float hTop = 0.0f;
    float hBot = 0.0f;
};

// Loads ff6hd's extracted TSV tile classification tables and town house_terraces.tsv.
class FieldTileDatabase {
public:
    bool loadFromDirectory(const std::string& gameDir);

    const TileClassification* lookupHash(uint64_t hash) const;
    const TileClassification* lookupCliffHash(uint64_t hash) const;
    uint64_t computeFormationHash(const emu::FrameSnapshot& snap, uint8_t layer,
                                  uint8_t formId, uint32_t charBase) const;
    uint64_t computeCliffFormationHash(const emu::FrameSnapshot& snap, uint8_t layer,
                                       uint8_t formId, uint32_t charBase) const;

    // Classifies a 16x16 formation via TSV hash lookup, falling back to WRAM 0x1E000 tile flags
    // only for synthetic test snapshots (real FF6 maps default unknown/animated tiles to floor).
    TileClassification classifyFormation(const emu::FrameSnapshot& snap, uint8_t layer,
                                         uint8_t formId, uint32_t charBase) const;

    // Returns interpolated ground terrace elevation in world units for a given hex mapId.
    float queryTerraceElevation(uint16_t mapId, float mapX, float mapY) const;

    size_t entryCount() const { return entries_.size() + cliffEntries_.size(); }
    size_t terraceCount() const { return terraces_.size(); }

    // Exposed for unit verification of role->height mapping.
    static TileClassification classifyRoleToken(const std::string& roleToken);
    static TileRole parseRoleToken(const std::string& roleToken);

private:
    bool loadTileTsv(const std::string& path,
                     std::unordered_map<uint64_t, TileClassification>& dst,
                     bool forceTree = false,
                     bool forceRoof = false);
    bool loadTerracesTsv(const std::string& path);

    std::unordered_map<uint64_t, TileClassification> entries_;
    std::unordered_map<uint64_t, TileClassification> cliffEntries_;
    std::vector<TerraceRegion> terraces_;
};

}  // namespace ff6

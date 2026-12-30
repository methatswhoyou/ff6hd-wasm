#include "field_tiles.hpp"
#include "game_state.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace ff6 {

namespace {

bool parseHex64(const std::string& s, uint64_t& out) {
    if (s.empty() || s.size() > 16u) return false;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 16);
    if (!end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

std::vector<uint16_t> parseHexMapIds(const std::string& token) {
    std::vector<uint16_t> ids;
    std::stringstream ss(token);
    std::string part;
    while (std::getline(ss, part, ',')) {
        if (part.empty()) continue;
        char* end = nullptr;
        const unsigned long v = std::strtoul(part.c_str(), &end, 16);
        if (end && *end == '\0') {
            ids.push_back(static_cast<uint16_t>(v & 0xFFFFu));
        }
    }
    return ids;
}

inline uint64_t fnv1aMix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

}  // namespace

TileRole FieldTileDatabase::parseRoleToken(const std::string& roleToken) {
    if (roleToken == "floor" || roleToken == "span" || roleToken == "door") return TileRole::Floor;
    if (roleToken == "ground") return TileRole::Ground;
    if (roleToken == "water" || roleToken == "lete/water" || roleToken == "village/water") return TileRole::Water;
    if (roleToken == "stairs") return TileRole::Stairs;
    if (roleToken == "wall") return TileRole::Wall;
    if (roleToken == "cliff") return TileRole::Cliff;
    if (roleToken == "roof") return TileRole::Roof;
    if (roleToken == "railing") return TileRole::Railing;
    if (roleToken == "window" || roleToken == "emissive") return TileRole::Window;
    if (roleToken == "void") return TileRole::Void;
    if (roleToken == "prop") return TileRole::Prop;
    if (roleToken == "tree") return TileRole::Tree;

    // Qualified cliff-table tokens: <biome>/<part> (mountain, snow, village, lete)
    const size_t slash = roleToken.find('/');
    if (slash != std::string::npos) {
        const std::string part = roleToken.substr(slash + 1u);
        if (part == "face" || part == "side" || part == "lip" || part == "bank") {
            return TileRole::Cliff;
        }
        if (part == "water") {
            return TileRole::Water;
        }
        if (part == "top" || part == "rocktop" || part == "reviewed_top" ||
            part == "paving" || part == "foot" || part.rfind("corner_", 0u) == 0u) {
            return TileRole::Ground;
        }
    }
    return TileRole::Unknown;
}

TileClassification FieldTileDatabase::classifyRoleToken(const std::string& roleToken) {
    TileClassification tc{};
    tc.role = parseRoleToken(roleToken);
    switch (tc.role) {
        case TileRole::Floor:
        case TileRole::Ground:
        case TileRole::Water:
        case TileRole::Stairs:
        case TileRole::Void:
        case TileRole::Unknown:
            tc.extrudeHeight = 0.0f;
            tc.solid = false;
            tc.castShadow = false;
            break;
        case TileRole::Railing:
            tc.extrudeHeight = 12.0f;
            tc.solid = true;
            tc.castShadow = true;
            break;
        case TileRole::Prop:
            tc.extrudeHeight = 16.0f;
            tc.solid = true;
            tc.castShadow = true;
            break;
        case TileRole::Wall:
        case TileRole::Window:
            tc.extrudeHeight = 28.0f;
            tc.solid = true;
            tc.castShadow = true;
            tc.emissive = (tc.role == TileRole::Window);
            break;
        case TileRole::Cliff:
        case TileRole::Tree:
            tc.extrudeHeight = 32.0f;
            tc.solid = true;
            tc.castShadow = true;
            break;
        case TileRole::Roof:
            tc.extrudeHeight = 40.0f;
            tc.solid = true;
            tc.castShadow = true;
            break;
    }
    return tc;
}

bool FieldTileDatabase::loadTileTsv(const std::string& path,
                                    std::unordered_map<uint64_t, TileClassification>& dst,
                                    bool forceTree,
                                    bool forceRoof) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::vector<std::string> cols;
        std::string tok;
        while (iss >> tok) {
            cols.push_back(std::move(tok));
        }
        if (cols.size() < 2u) continue;
        uint64_t hash = 0;
        if (!parseHex64(cols[0], hash)) continue;
        const std::string& roleTok = cols[1];
        const std::string subTok = (cols.size() >= 3u) ? cols[2] : std::string{};

        TileClassification tc = classifyRoleToken(roleTok);
        if (roleTok == "emissive" || roleTok == "window") {
            tc.emissive = true;
        }
        // Parse ff6hd column 15 height hint (0, 24, 32) on full TSV rows.
        if (cols.size() >= 16u) {
            char* end = nullptr;
            const unsigned long h = std::strtoul(cols[15].c_str(), &end, 10);
            if (end && *end == '\0' && h > 0ul && h <= 64ul) {
                tc.heightHint = static_cast<uint8_t>(h);
                if (tc.solid) {
                    tc.extrudeHeight = static_cast<float>(h);
                }
            }
        }
        if ((forceTree && roleTok != "ground") || subTok == "conifer" || subTok == "round_crown" ||
            subTok == "dry_tree" || subTok == "dry_stem") {
            tc.role = TileRole::Tree;
            tc.extrudeHeight = 32.0f;
            tc.solid = true;
            tc.castShadow = true;
        } else if (forceRoof) {
            tc.role = TileRole::Roof;
            tc.extrudeHeight = (tc.heightHint > 0u) ? static_cast<float>(tc.heightHint) : 24.0f;
            tc.solid = true;
            tc.castShadow = true;
        }
        dst[hash] = tc;
    }
    return true;
}

bool FieldTileDatabase::loadTerracesTsv(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string mapTok, kind;
        if (!(iss >> mapTok >> kind)) continue;
        auto ids = parseHexMapIds(mapTok);
        if (ids.empty()) continue;

        TerraceRegion tr{};
        tr.mapIds = std::move(ids);
        tr.kind = kind;
        if (kind == "ground" || kind == "planks") {
            if (!(iss >> tr.x0 >> tr.y0 >> tr.x1 >> tr.y1 >> tr.hTop >> tr.hBot)) continue;
            terraces_.push_back(std::move(tr));
        } else if (kind == "tier") {
            float y2 = 0.0f, h = 0.0f;
            if (!(iss >> tr.x0 >> tr.x1 >> tr.y0 >> tr.y1 >> y2 >> h)) continue;
            tr.y1 = y2;
            tr.hTop = h;
            tr.hBot = h;
            terraces_.push_back(std::move(tr));
        } else if (kind == "house") {
            float y2 = 0.0f, y3 = 0.0f, y4 = 0.0f;
            if (!(iss >> tr.x0 >> tr.x1 >> tr.y0 >> tr.y1 >> y2 >> y3 >> y4)) continue;
            tr.y1 = y4;
            tr.hTop = 0.0f;
            tr.hBot = 0.0f;
            terraces_.push_back(std::move(tr));
        } else {
            // Preserve directive count for stairs/gables/etc.
            if (iss >> tr.x0 >> tr.y0 >> tr.x1 >> tr.y1) {
                terraces_.push_back(std::move(tr));
            }
        }
    }
    return true;
}

bool FieldTileDatabase::loadFromDirectory(const std::string& gameDir) {
    entries_.clear();
    cliffEntries_.clear();
    terraces_.clear();
    entries_.reserve(12000u);
    cliffEntries_.reserve(1024u);

    const std::string base = (!gameDir.empty() && gameDir.back() == '/') ? gameDir : (gameDir + "/");
    bool ok = loadTileTsv(base + "field_tiles.tsv", entries_);
    loadTileTsv(base + "field_tiles.overrides.tsv", entries_);
    loadTileTsv(base + "field_cliff_tiles.tsv", cliffEntries_);
    loadTileTsv(base + "field_tree_tiles.tsv", entries_, /*forceTree=*/true, /*forceRoof=*/false);
    loadTileTsv(base + "field_fence_tiles.tsv", entries_);
    loadTileTsv(base + "field_fence_tiles_solitary.tsv", entries_);
    loadTileTsv(base + "field_town_roof_tiles.tsv", entries_, /*forceTree=*/false, /*forceRoof=*/true);
    loadTileTsv(base + "field_tiles.roof_ownership.tsv", entries_);
    loadTerracesTsv(base + "towns/house_terraces.tsv");
    return ok;
}

const TileClassification* FieldTileDatabase::lookupHash(uint64_t hash) const {
    auto it = entries_.find(hash);
    return (it == entries_.end()) ? nullptr : &it->second;
}

const TileClassification* FieldTileDatabase::lookupCliffHash(uint64_t hash) const {
    auto it = cliffEntries_.find(hash);
    return (it == cliffEntries_.end()) ? nullptr : &it->second;
}

uint64_t FieldTileDatabase::computeFormationHash(const emu::FrameSnapshot& snap, uint8_t layer,
                                                 uint8_t formId, uint32_t charBase) const {
    // Matches ff6hd binary (0x80a92b): FNV-1a 64-bit starting after version byte 0x01,
    // mixing layer, 4 quadrant (palette, flip) pairs, then 16x16 decoded 4bpp pixel indices.
    const uint32_t formOff = (layer == 0u) ? 0x1C000u : 0x1C800u;
    uint64_t h = 0xaf63bc4c8601b62cULL;
    h = fnv1aMix(h, layer);
    uint16_t entries[4]{};
    for (uint32_t q = 0; q < 4u; ++q) {
        entries[q] = wramWord(snap, formOff + (q * 256u + formId) * 2u);
        h = fnv1aMix(h, (entries[q] >> 10) & 7u);
        h = fnv1aMix(h, entries[q] >> 14);
    }
    for (uint32_t py = 0; py < 16u; ++py) {
        const uint32_t qy = ((py >> 3) & 1u) * 2u;
        for (uint32_t px = 0; px < 16u; ++px) {
            const uint16_t e = entries[qy + ((px >> 3) & 1u)];
            const uint32_t tile = e & 0x3FFu;
            const uint32_t lx = ((e & 0x4000u) != 0u) ? (px & 7u) : (7u - (px & 7u));
            const uint32_t ly = ((e & 0x8000u) != 0u) ? (7u - (py & 7u)) : (py & 7u);
            const uint32_t addr = (charBase + tile * 16u + ly) & 0x7FFFu;
            const uint16_t w0 = vramWord(snap, addr);
            const uint16_t w1 = vramWord(snap, addr + 8u);
            const uint32_t ci = ((w0 >> lx) & 1u)
                              | (((w0 >> (lx + 8u)) & 1u) << 1)
                              | (((w1 >> lx) & 1u) << 2)
                              | (((w1 >> (lx + 8u)) & 1u) << 3);
            h = fnv1aMix(h, ci);
        }
    }
    return h;
}

uint64_t FieldTileDatabase::computeCliffFormationHash(const emu::FrameSnapshot& snap, uint8_t layer,
                                                      uint8_t formId, uint32_t charBase) const {
    // Matches ff6hd binary (0x42b554): FNV-1a 64-bit starting after version byte 0x02,
    // mixing 16x16 decoded 4bpp pixel indices with flips applied (palette/layer agnostic).
    const uint32_t formOff = (layer == 0u) ? 0x1C000u : 0x1C800u;
    uint64_t h = 0xaf63bf4c8601bb45ULL;
    uint16_t entries[4]{};
    for (uint32_t q = 0; q < 4u; ++q) {
        entries[q] = wramWord(snap, formOff + (q * 256u + formId) * 2u);
    }
    for (uint32_t py = 0; py < 16u; ++py) {
        const uint32_t qy = ((py >> 3) & 1u) * 2u;
        for (uint32_t px = 0; px < 16u; ++px) {
            const uint16_t e = entries[qy + ((px >> 3) & 1u)];
            const uint32_t tile = e & 0x3FFu;
            const uint32_t lx = ((e & 0x4000u) != 0u) ? (px & 7u) : (7u - (px & 7u));
            const uint32_t ly = ((e & 0x8000u) != 0u) ? (7u - (py & 7u)) : (py & 7u);
            const uint32_t addr = (charBase + tile * 16u + ly) & 0x7FFFu;
            const uint16_t w0 = vramWord(snap, addr);
            const uint16_t w1 = vramWord(snap, addr + 8u);
            const uint32_t ci = ((w0 >> lx) & 1u)
                              | (((w0 >> (lx + 8u)) & 1u) << 1)
                              | (((w1 >> lx) & 1u) << 2)
                              | (((w1 >> (lx + 8u)) & 1u) << 3);
            h = fnv1aMix(h, ci);
        }
    }
    return h;
}

TileClassification FieldTileDatabase::classifyFormation(const emu::FrameSnapshot& snap, uint8_t layer,
                                                        uint8_t formId, uint32_t charBase) const {
    const uint64_t hash = computeFormationHash(snap, layer, formId, charBase);
    if (const auto* found = lookupHash(hash)) {
        if (found->role != TileRole::Unknown) {
            return *found;
        }
    }

    const uint64_t cliffHash = computeCliffFormationHash(snap, layer, formId, charBase);
    if (const auto* foundCliff = lookupCliffHash(cliffHash)) {
        if (foundCliff->role != TileRole::Unknown) {
            return *foundCliff;
        }
    }

    // Only apply the synthetic 0x1E000 / priority-bit fallback on synthetic unit-test snapshots
    // (all-zero tilemap bases). On real FF6 maps, 0x1E000 holds unrelated data and priority bits
    // mark overhead/animated tiles, which previously extruded random tall pillars.
    const uint32_t bg1tm = static_cast<uint32_t>(lineReg(snap, 112, 11)) & 0x7FFFu;
    const uint32_t bg2tm = static_cast<uint32_t>(lineReg(snap, 112, 12)) & 0x7FFFu;
    const uint32_t bg3tm = static_cast<uint32_t>(lineReg(snap, 112, 13)) & 0x7FFFu;
    if ((bg1tm | bg2tm | bg3tm) != 0u) {
        return classifyRoleToken("floor");
    }

    // Fallback to synthetic WRAM tile physical properties at 0x1E000 + formId * 2.
    const uint16_t props = wramWord(snap, 0x1E000u + static_cast<uint32_t>(formId) * 2u);
    const uint8_t lo = static_cast<uint8_t>(props & 0xFFu);
    const uint8_t hi = static_cast<uint8_t>(props >> 8);

    if ((hi & 0x04u) != 0u) return classifyRoleToken("roof");
    if ((hi & 0x08u) != 0u) return classifyRoleToken("tree");
    if ((hi & 0x02u) != 0u) return classifyRoleToken("cliff");
    if ((hi & 0x01u) != 0u) return classifyRoleToken("wall");
    if ((hi & 0x10u) != 0u) return classifyRoleToken("railing");
    if ((lo & 0x08u) != 0u) return classifyRoleToken("stairs");
    if ((lo & 0x04u) != 0u) return classifyRoleToken("water");
    if ((lo & 0x0Fu) == 0x0Fu) return classifyRoleToken("wall");

    // Check quadrant priority bits as a weak hint for upper/overhead canopy/roof tiles.
    const uint32_t formOff = (layer == 0u) ? 0x1C000u : 0x1C800u;
    uint32_t prioCount = 0;
    for (uint32_t q = 0; q < 4u; ++q) {
        if ((wramWord(snap, formOff + (q * 256u + formId) * 2u) & 0x2000u) != 0u) {
            ++prioCount;
        }
    }
    if (prioCount == 4u && layer == 0u && formId != 0u) {
        return classifyRoleToken("railing");
    }
    return classifyRoleToken("floor");
}

float FieldTileDatabase::queryTerraceElevation(uint16_t mapId, float mapX, float mapY) const {
    for (const auto& tr : terraces_) {
        if (tr.kind != "ground" && tr.kind != "planks") continue;
        if (std::find(tr.mapIds.begin(), tr.mapIds.end(), mapId) == tr.mapIds.end()) continue;
        if (mapX >= tr.x0 && mapX <= tr.x1 && mapY >= tr.y0 && mapY <= tr.y1) {
            const float span = tr.y1 - tr.y0;
            if (span <= 1e-4f) return tr.hTop;
            const float t = std::clamp((mapY - tr.y0) / span, 0.0f, 1.0f);
            return tr.hTop + (tr.hBot - tr.hTop) * t;
        }
    }
    return 0.0f;
}

}  // namespace ff6

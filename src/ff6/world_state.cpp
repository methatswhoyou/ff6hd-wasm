#include "world_state.hpp"

#include <algorithm>
#include <cmath>

namespace ff6 {

namespace {

// Constants mirroring extracted/shaders/world/world.glsl
constexpr uint16_t kPxGround = 0u;
constexpr uint16_t kPxWater  = 1u;
constexpr uint16_t kPxRock   = 2u;
constexpr uint16_t kPxTree   = 3u;

constexpr uint16_t kTkGround   = 0u;
constexpr uint16_t kTkWater    = 1u;
constexpr uint16_t kTkMountain = 2u;
constexpr uint16_t kTkForest   = 3u;

constexpr uint16_t kMatGround = 0u;
constexpr uint16_t kMatWater  = 1u;
constexpr uint16_t kMatRock   = 2u;
constexpr uint16_t kMatCanopy = 3u;

constexpr uint16_t kSemSea    = 0u;
constexpr uint16_t kSemGrass  = 4u;
constexpr uint16_t kSemForest = 7u;
constexpr uint16_t kSemDesert = 11u;
constexpr uint16_t kSemSnow   = 12u;
constexpr uint16_t kSemCliff  = 15u;

inline int16_t signExtend13(int32_t v) {
    v &= 0x1FFF;
    if (v & 0x1000) v -= 0x2000;
    return static_cast<int16_t>(v);
}

inline void fnvMix(uint64_t& h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
}

inline uint16_t classifyColorRgb(float r, float g, float b) {
    if (b > r + 0.14f && b > g + 0.04f) {
        return kPxWater;
    }
    if (g > r + 0.08f && g > b + 0.08f && g < 0.62f) {
        return kPxTree;
    }
    const bool neutralBright =
        (std::fabs(r - g) < 0.12f && std::fabs(g - b) < 0.14f && (r + g + b) > 0.72f);
    const bool rockyBrown =
        (r > 0.42f && g > 0.34f && b > 0.28f && (r - b) < 0.22f && g < r + 0.05f);
    if (neutralBright || rockyBrown) {
        return kPxRock;
    }
    return kPxGround;
}

inline void cgramToRgb(uint16_t bgr555, float& r, float& g, float& b) {
    r = static_cast<float>(bgr555 & 31u) / 31.0f;
    g = static_cast<float>((bgr555 >> 5) & 31u) / 31.0f;
    b = static_cast<float>((bgr555 >> 10) & 31u) / 31.0f;
}

inline float wrapWorldPx(float v) {
    float w = std::fmod(v, 4096.0f);
    if (w < 0.0f) w += 4096.0f;
    return w;
}

}  // namespace

WorldMapState extractWorldMapState(const emu::FrameSnapshot& snap, const FieldMapState& fieldState) {
    WorldMapState ws{};
    ws.isWorldMode = (fieldState.mode == SceneMode::World);
    ws.worldId = static_cast<uint8_t>(fieldState.mapId & 3u);

    ws.m7a = static_cast<int16_t>(lineReg(snap, 112, 24) & 0xFFFF);
    ws.m7b = static_cast<int16_t>(lineReg(snap, 112, 25) & 0xFFFF);
    ws.m7c = static_cast<int16_t>(lineReg(snap, 112, 26) & 0xFFFF);
    ws.m7d = static_cast<int16_t>(lineReg(snap, 112, 27) & 0xFFFF);
    ws.m7x = signExtend13(lineReg(snap, 112, 28));
    ws.m7y = signExtend13(lineReg(snap, 112, 29));
    ws.m7h = signExtend13(lineReg(snap, 112, 30));
    ws.m7v = signExtend13(lineReg(snap, 112, 31));

    const uint8_t tx = wramByte(snap, 0x1F60u);
    const uint8_t ty = wramByte(snap, 0x1F61u);
    if (tx == 0u && ty == 0u) {
        ws.worldX = wrapWorldPx(static_cast<float>(ws.m7x));
        ws.worldZ = wrapWorldPx(static_cast<float>(ws.m7y));
    } else {
        ws.worldX = wrapWorldPx(static_cast<float>(tx) * 16.0f + 8.0f);
        ws.worldZ = wrapWorldPx(static_cast<float>(ty) * 16.0f + 8.0f);
    }

    const uint8_t vehBits = wramByte(snap, 0x1F64u);
    const uint8_t altByte = wramByte(snap, 0x00E2u);
    const int16_t m7aTop = static_cast<int16_t>(lineReg(snap, 64, 24) & 0xFFFF);
    const int16_t m7aBot = static_cast<int16_t>(lineReg(snap, 192, 24) & 0xFFFF);
    const bool perspectiveTilt = (std::abs(static_cast<int>(m7aBot)) != std::abs(static_cast<int>(m7aTop)));

    if ((vehBits & 0x02u) != 0u || perspectiveTilt || altByte > 8u) {
        ws.vehicle = WorldVehicle::Airship;
        ws.altitude = std::clamp(static_cast<float>(altByte > 0u ? altByte : 48u), 20.0f, 85.0f);
    } else if ((vehBits & 0x01u) != 0u) {
        ws.vehicle = WorldVehicle::Chocobo;
        ws.altitude = 0.0f;
    } else {
        ws.vehicle = WorldVehicle::Foot;
        ws.altitude = 0.0f;
    }

    if (ws.m7a != 0 || ws.m7b != 0) {
        ws.yawRad = std::atan2(-static_cast<float>(ws.m7b), static_cast<float>(ws.m7a));
    }

    // Fast FNV-1a signature over world map tiles, tile->char map, and palette.
    uint64_t h = 1469598103934665603ULL;
    fnvMix(h, ws.worldId);
    for (uint32_t off = 0x10000u; off < 0x20000u; off += 16u) {
        fnvMix(h, wramByte(snap, off));
    }
    for (uint32_t off = 0x6F50u; off < 0x7350u; off += 4u) {
        fnvMix(h, wramByte(snap, off));
    }
    for (uint32_t i = 0; i < 256u; ++i) {
        fnvMix(h, snap.cgram[i]);
    }
    ws.mapSignature = h;
    return ws;
}

void buildWorldLut(const emu::FrameSnapshot& snap, WorldLutData& out) {
    out.lut.fill(0u);
    out.mat.fill(0u);
    out.waterTiles = 0u;
    out.groundTiles = 0u;
    out.rockTiles = 0u;
    out.canopyTiles = 0u;

    // Row 1: pixClass(c) for all 256 CGRAM entries.
    std::array<uint16_t, 256u> pixClass{};
    std::array<float, 256u> colR{}, colG{}, colB{};
    for (uint32_t c = 0; c < 256u; ++c) {
        cgramToRgb(snap.cgram[c], colR[c], colG[c], colB[c]);
        const uint16_t pc = classifyColorRgb(colR[c], colG[c], colB[c]);
        pixClass[c] = pc;
        out.lut[1u * 256u + c] = pc;
    }

    // Row 6 = 0 (automatic mode, haveCatalogue() == false)
    out.lut[6u * 256u + 0u] = 0u;

    for (uint32_t t = 0; t < 256u; ++t) {
        std::array<uint32_t, 4u> classCounts{};
        std::array<uint16_t, 256u> idxHist{};
        float sumR = 0.0f, sumG = 0.0f, sumB = 0.0f;

        const uint32_t tileGridX = (t & 15u) * 16u;
        const uint32_t tileGridY = (t >> 4) * 16u;

        for (uint32_t py = 0; py < 16u; ++py) {
            for (uint32_t px = 0; px < 16u; ++px) {
                const uint32_t q = ((py >> 3) & 1u) * 2u + ((px >> 3) & 1u);
                const uint32_t ch = wramByte(snap, 0x6F50u + t * 4u + q);
                const uint32_t c = vramWord(snap, ch * 64u + (py & 7u) * 8u + (px & 7u)) >> 8;
                const uint16_t pc = pixClass[c & 255u];

                uint16_t mat = kMatGround;
                if (pc == kPxWater) {
                    mat = kMatWater;
                    ++classCounts[kPxWater];
                } else if (pc == kPxRock) {
                    mat = kMatRock;
                    ++classCounts[kPxRock];
                } else if (pc == kPxTree) {
                    mat = kMatCanopy;
                    ++classCounts[kPxTree];
                } else {
                    mat = kMatGround;
                    ++classCounts[kPxGround];
                }

                out.mat[(tileGridY + py) * 256u + (tileGridX + px)] = mat;
                ++idxHist[c & 255u];
                sumR += colR[c & 255u];
                sumG += colG[c & 255u];
                sumB += colB[c & 255u];
            }
        }

        // Most common color index for tileFill (Row 2).
        uint16_t fillIdx = 0u;
        uint16_t maxFreq = 0u;
        for (uint32_t c = 0; c < 256u; ++c) {
            if (idxHist[c] > maxFreq) {
                maxFreq = idxHist[c];
                fillIdx = static_cast<uint16_t>(c);
            }
        }

        const float inv = 1.0f / 256.0f;
        const float avgR = sumR * inv;
        const float avgG = sumG * inv;
        const float avgB = sumB * inv;

        // Dominant tile kind (Row 0) & semantic (Row 3).
        uint16_t kind = kTkGround;
        uint16_t sem = kSemGrass;
        if (classCounts[kPxWater] >= 128u) {
            kind = kTkWater;
            sem = kSemSea;
            ++out.waterTiles;
        } else if (classCounts[kPxRock] >= 96u) {
            kind = kTkMountain;
            sem = (avgR > 0.80f && avgG > 0.80f && avgB > 0.80f) ? kSemSnow : kSemCliff;
            ++out.rockTiles;
        } else if (classCounts[kPxTree] >= 96u) {
            kind = kTkForest;
            sem = kSemForest;
            ++out.canopyTiles;
        } else {
            kind = kTkGround;
            if (avgR > 0.65f && avgG > 0.50f && avgB < 0.35f) {
                sem = kSemDesert;
            } else if (avgR > 0.80f && avgG > 0.80f && avgB > 0.80f) {
                sem = kSemSnow;
            } else {
                sem = kSemGrass;
            }
            ++out.groundTiles;
        }

        out.lut[0u * 256u + t] = kind;
        out.lut[2u * 256u + t] = fillIdx;
        out.lut[3u * 256u + t] = sem;
        out.lut[4u * 256u + t] = 0x88u;
        out.lut[5u * 256u + t] = (kind == kTkMountain) ? 14u : 0u;
        out.lut[7u * 256u + t] = static_cast<uint16_t>(t);
    }
}

}  // namespace ff6

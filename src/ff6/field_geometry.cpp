#include "field_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace ff6 {

namespace {

inline void pushQuad(std::vector<FieldVertex>& verts, std::vector<uint32_t>& idx,
                     const FieldVertex& v0, const FieldVertex& v1,
                     const FieldVertex& v2, const FieldVertex& v3) {
    const uint32_t base = static_cast<uint32_t>(verts.size());
    verts.push_back(v0);
    verts.push_back(v1);
    verts.push_back(v2);
    verts.push_back(v3);
    idx.push_back(base + 0u);
    idx.push_back(base + 2u);
    idx.push_back(base + 1u);
    idx.push_back(base + 1u);
    idx.push_back(base + 2u);
    idx.push_back(base + 3u);
}

inline void pushSpriteQuad(std::vector<SpriteVertex>& verts, std::vector<uint32_t>& idx,
                           const SpriteVertex& v0, const SpriteVertex& v1,
                           const SpriteVertex& v2, const SpriteVertex& v3) {
    const uint32_t base = static_cast<uint32_t>(verts.size());
    verts.push_back(v0);
    verts.push_back(v1);
    verts.push_back(v2);
    verts.push_back(v3);
    idx.push_back(base + 0u);
    idx.push_back(base + 2u);
    idx.push_back(base + 1u);
    idx.push_back(base + 1u);
    idx.push_back(base + 2u);
    idx.push_back(base + 3u);
}

inline void pushBlobQuad(std::vector<BlobVertex>& verts, std::vector<uint32_t>& idx,
                         float cx, float y, float cz, float rx, float rz) {
    const uint32_t base = static_cast<uint32_t>(verts.size());
    verts.push_back({cx - rx, y, cz - rz, -1.0f, -1.0f});
    verts.push_back({cx + rx, y, cz - rz, 1.0f, -1.0f});
    verts.push_back({cx - rx, y, cz + rz, -1.0f, 1.0f});
    verts.push_back({cx + rx, y, cz + rz, 1.0f, 1.0f});
    idx.push_back(base + 0u);
    idx.push_back(base + 2u);
    idx.push_back(base + 1u);
    idx.push_back(base + 1u);
    idx.push_back(base + 2u);
    idx.push_back(base + 3u);
}

struct CellInfo {
    uint8_t formId = 0;
    TileClassification tc{};
    float baseY = 0.0f;
    float topY = 0.0f;
    float mode = 0.0f;
};

}  // namespace

void FieldGeometryBuilder::build(const emu::FrameSnapshot& snap,
                                 const FieldMapState& state,
                                 const FieldTileDatabase& db,
                                 FieldMesh& out) const {
    out.clear();

    constexpr int kWinW = 28;
    constexpr int kWinH = 24;
    constexpr float kTile = 16.0f;

    const int startTx = (state.scrollX1 >> 4) - 6;
    const int startTy = (state.scrollY1 >> 4) - 5;

    // Cache classification per formId (max 256) to keep rebuilds fast at 60 Hz.
    std::vector<TileClassification> formCache(256u);
    std::vector<bool> formCached(256u, false);
    auto classifyCached = [&](uint8_t formId) -> TileClassification {
        if (!formCached[formId]) {
            formCache[formId] = db.classifyFormation(snap, 0u, formId, state.charBase1);
            formCached[formId] = true;
        }
        return formCache[formId];
    };

    std::vector<CellInfo> grid(static_cast<size_t>(kWinW * kWinH));
    auto cellAt = [&](int gx, int gy) -> const CellInfo* {
        if (gx < 0 || gx >= kWinW || gy < 0 || gy >= kWinH) return nullptr;
        return &grid[static_cast<size_t>(gy * kWinW + gx)];
    };

    for (int gy = 0; gy < kWinH; ++gy) {
        for (int gx = 0; gx < kWinW; ++gx) {
            const int tx = startTx + gx;
            const int ty = startTy + gy;
            const uint32_t wx = static_cast<uint32_t>(tx) & state.bg1ClipX;
            const uint32_t wy = static_cast<uint32_t>(ty) & state.bg1ClipY;
            const uint8_t formId = wramByte(snap, 0x10000u + wy * 256u + wx);

            CellInfo ci{};
            ci.formId = formId;
            ci.tc = classifyCached(formId);

            const float mx = static_cast<float>(tx) * kTile;
            const float my = static_cast<float>(ty) * kTile;
            ci.baseY = db.queryTerraceElevation(state.mapId, mx + 8.0f, my + 8.0f);
            ci.topY = ci.baseY + ci.tc.extrudeHeight;

            if (ci.tc.role == TileRole::Water) {
                ci.mode = 4.0f;
            } else if (ci.tc.role == TileRole::Tree || ci.tc.role == TileRole::Prop) {
                ci.mode = 3.0f;
            } else if (ci.tc.role == TileRole::Roof || ci.tc.role == TileRole::Cliff) {
                ci.mode = 2.0f;
            } else {
                ci.mode = 0.0f;
            }
            grid[static_cast<size_t>(gy * kWinW + gx)] = ci;
        }
    }

    auto cornerAo = [&](int gx, int gy, int dx, int dy, float myTop) -> float {
        int occ = 0;
        if (const auto* a = cellAt(gx + dx, gy); a && a->topY > myTop + 4.0f) ++occ;
        if (const auto* b = cellAt(gx, gy + dy); b && b->topY > myTop + 4.0f) ++occ;
        if (const auto* c = cellAt(gx + dx, gy + dy); c && c->topY > myTop + 4.0f) ++occ;
        if (occ >= 2) return 0.58f;
        if (occ == 1) return 0.78f;
        return 1.0f;
    };

    out.vertices.reserve(static_cast<size_t>(kWinW * kWinH) * 16u);
    out.indices.reserve(static_cast<size_t>(kWinW * kWinH) * 24u);

    for (int gy = 0; gy < kWinH; ++gy) {
        for (int gx = 0; gx < kWinW; ++gx) {
            const CellInfo& ci = grid[static_cast<size_t>(gy * kWinW + gx)];
            const float x0 = static_cast<float>(startTx + gx) * kTile;
            const float x1 = x0 + kTile;
            const float m0 = static_cast<float>(startTy + gy) * kTile;
            const float m1 = m0 + kTile;

            if (ci.tc.role == TileRole::Void) {
                continue;
            }

            // Trees/props keep a walkable ground tile underneath + an upright 3D billboard canopy.
            if (ci.tc.role == TileRole::Tree || ci.tc.role == TileRole::Prop) {
                const float y = ci.baseY;
                const float ao00 = cornerAo(gx, gy, -1, -1, y);
                const float ao10 = cornerAo(gx, gy, 1, -1, y);
                const float ao01 = cornerAo(gx, gy, -1, 1, y);
                const float ao11 = cornerAo(gx, gy, 1, 1, y);
                // Ground slab (HD-2D invariant: z = my + y)
                pushQuad(
                    out.vertices, out.indices,
                    {x0, y, m0 + y, x0, m0, 0.0f, 1.0f, 0.0f, ao00 * 0.75f, 0.0f},
                    {x1, y, m0 + y, x1, m0, 0.0f, 1.0f, 0.0f, ao10 * 0.75f, 0.0f},
                    {x0, y, m1 + y, x0, m1, 0.0f, 1.0f, 0.0f, ao01 * 0.75f, 0.0f},
                    {x1, y, m1 + y, x1, m1, 0.0f, 1.0f, 0.0f, ao11 * 0.75f, 0.0f});
                ++out.floorQuads;

                // Upright 3D canopy/prop billboard standing on tile center
                const float h = ci.tc.extrudeHeight;
                const float midM = m0 + kTile * 0.6f;
                const float yt = y + h;
                pushQuad(
                    out.vertices, out.indices,
                    {x0, yt, midM + y, x0, m0, 0.0f, 0.25f, 0.968f, 1.0f, 3.0f},
                    {x1, yt, midM + y, x1, m0, 0.0f, 0.25f, 0.968f, 1.0f, 3.0f},
                    {x0, y, midM + y, x0, m1, 0.0f, 0.25f, 0.968f, 0.72f, 3.0f},
                    {x1, y, midM + y, x1, m1, 0.0f, 0.25f, 0.968f, 0.72f, 3.0f});
                // Contact shadow blob beneath tree/prop
                pushBlobQuad(out.blobVerts, out.blobIndices, x0 + 8.0f, y + 0.2f, midM + y, 9.0f, 6.0f);
                ++out.extrudedQuads;
                continue;
            }

            if (ci.tc.extrudeHeight <= 0.0f) {
                const float y = ci.baseY;
                const float ao00 = cornerAo(gx, gy, -1, -1, y);
                const float ao10 = cornerAo(gx, gy, 1, -1, y);
                const float ao01 = cornerAo(gx, gy, -1, 1, y);
                const float ao11 = cornerAo(gx, gy, 1, 1, y);
                // Floor / ground / water / stairs (HD-2D invariant: z = my + y)
                pushQuad(
                    out.vertices, out.indices,
                    {x0, y, m0 + y, x0, m0, 0.0f, 1.0f, 0.0f, ao00, ci.mode},
                    {x1, y, m0 + y, x1, m0, 0.0f, 1.0f, 0.0f, ao10, ci.mode},
                    {x0, y, m1 + y, x0, m1, 0.0f, 1.0f, 0.0f, ao01, ci.mode},
                    {x1, y, m1 + y, x1, m1, 0.0f, 1.0f, 0.0f, ao11, ci.mode});
                ++out.floorQuads;
            } else {
                // Extruded wall / cliff / roof / railing volume
                const float yb = ci.baseY;
                const float yt = ci.topY;

                // Top cap (HD-2D invariant: z = my + y)
                pushQuad(
                    out.vertices, out.indices,
                    {x0, yt, m0 + yt, x0, m0, 0.0f, 1.0f, 0.0f, 1.0f, ci.mode},
                    {x1, yt, m0 + yt, x1, m0, 0.0f, 1.0f, 0.0f, 1.0f, ci.mode},
                    {x0, yt, m1 + yt, x0, m1, 0.0f, 1.0f, 0.0f, 1.0f, ci.mode},
                    {x1, yt, m1 + yt, x1, m1, 0.0f, 1.0f, 0.0f, 1.0f, ci.mode});
                ++out.extrudedQuads;

                // Front south-facing vertical wall face
                const auto* south = cellAt(gx, gy + 1);
                if (!south || south->topY < yt - 0.5f) {
                    const float yLow = south ? std::min(yb, south->topY) : yb;
                    pushQuad(
                        out.vertices, out.indices,
                        {x0, yt, m1 + yt, x0, m0, 0.0f, 0.0f, 1.0f, 0.96f, ci.mode},
                        {x1, yt, m1 + yt, x1, m0, 0.0f, 0.0f, 1.0f, 0.96f, ci.mode},
                        {x0, yLow, m1 + yLow, x0, m1, 0.0f, 0.0f, 1.0f, 0.68f, ci.mode},
                        {x1, yLow, m1 + yLow, x1, m1, 0.0f, 0.0f, 1.0f, 0.68f, ci.mode});
                    ++out.extrudedQuads;
                }

                // North back face (for closed shadow volumes)
                const auto* north = cellAt(gx, gy - 1);
                if (!north || north->topY < yt - 0.5f) {
                    const float yLow = north ? std::min(yb, north->topY) : yb;
                    pushQuad(
                        out.vertices, out.indices,
                        {x1, yt, m0 + yt, x1, m0, 0.0f, 0.0f, -1.0f, 0.85f, ci.mode},
                        {x0, yt, m0 + yt, x0, m0, 0.0f, 0.0f, -1.0f, 0.85f, ci.mode},
                        {x1, yLow, m0 + yLow, x1, m1, 0.0f, 0.0f, -1.0f, 0.58f, ci.mode},
                        {x0, yLow, m0 + yLow, x0, m1, 0.0f, 0.0f, -1.0f, 0.58f, ci.mode});
                    ++out.extrudedQuads;
                }

                // West side face
                const auto* west = cellAt(gx - 1, gy);
                if (!west || west->topY < yt - 0.5f) {
                    const float yLow = west ? std::min(yb, west->topY) : yb;
                    pushQuad(
                        out.vertices, out.indices,
                        {x0, yt, m0 + yt, x0, m0, -1.0f, 0.0f, 0.0f, 0.90f, ci.mode},
                        {x0, yt, m1 + yt, x1, m0, -1.0f, 0.0f, 0.0f, 0.90f, ci.mode},
                        {x0, yLow, m0 + yLow, x0, m1, -1.0f, 0.0f, 0.0f, 0.62f, ci.mode},
                        {x0, yLow, m1 + yLow, x1, m1, -1.0f, 0.0f, 0.0f, 0.62f, ci.mode});
                    ++out.extrudedQuads;
                }

                // East side face
                const auto* east = cellAt(gx + 1, gy);
                if (!east || east->topY < yt - 0.5f) {
                    const float yLow = east ? std::min(yb, east->topY) : yb;
                    pushQuad(
                        out.vertices, out.indices,
                        {x1, yt, m1 + yt, x1, m0, 1.0f, 0.0f, 0.0f, 0.92f, ci.mode},
                        {x1, yt, m0 + yt, x0, m0, 1.0f, 0.0f, 0.0f, 0.92f, ci.mode},
                        {x1, yLow, m1 + yLow, x1, m1, 1.0f, 0.0f, 0.0f, 0.64f, ci.mode},
                        {x1, yLow, m0 + yLow, x0, m1, 1.0f, 0.0f, 0.0f, 0.64f, ci.mode});
                    ++out.extrudedQuads;
                }
            }
        }
    }

    // Center focus on visible diorama (or party position if inside window).
    const float fx = static_cast<float>(state.scrollX1) + 128.0f;
    const float fz = static_cast<float>(state.scrollY1) + 112.0f;
    const float fy = db.queryTerraceElevation(state.mapId, fx, fz);
    out.focusWorld[0] = fx;
    out.focusWorld[1] = fy;
    out.focusWorld[2] = fz + fy;

    // Emit 3D upright OAM sprite billboards + ground contact shadow blobs.
    // FF6 field engine configures OBSEL for 16x16 small / 32x32 large sprites (unlike default 8x8/16x16).
    const bool realFf6Field = ((static_cast<uint32_t>(lineReg(snap, 112, 11)) & 0x7FFFu) == 0x4800u);
    for (const auto& sp : state.sprites) {
        const bool is16 = realFf6Field ? true : sp.large;
        const float size = is16 ? (sp.large && realFf6Field ? 32.0f : 16.0f) : 8.0f;
        const float mx = static_cast<float>(state.scrollX1 + sp.screenX);
        const float my = static_cast<float>(state.scrollY1 + sp.screenY);
        const float gy = db.queryTerraceElevation(state.mapId, mx + size * 0.5f, my + size * 0.75f);
        const float zBase = my + size + gy;
        const float flags = static_cast<float>((sp.hflip ? 1 : 0) | (sp.vflip ? 2 : 0) | (is16 ? 4 : 0));

        const float u0 = sp.hflip ? 1.0f : 0.0f;
        const float u1 = sp.hflip ? 0.0f : 1.0f;
        const float v0 = sp.vflip ? 1.0f : 0.0f;
        const float v1 = sp.vflip ? 0.0f : 1.0f;

        pushSpriteQuad(
            out.spriteVerts, out.spriteIndices,
            {mx, gy + size, zBase, u0, v0, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags},
            {mx + size, gy + size, zBase, u1, v0, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags},
            {mx, gy, zBase, u0, v1, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags},
            {mx + size, gy, zBase, u1, v1, static_cast<float>(sp.tile), static_cast<float>(sp.palette), flags});

        // Ground contact shadow quad consumed directly by Phase 3 field_blob.{vert,frag}.wgsl.
        pushBlobQuad(out.blobVerts, out.blobIndices, mx + size * 0.5f, gy + 0.25f, zBase - 1.0f,
                     size * 0.55f, size * 0.35f);
        ++out.spriteCount;
    }
}

}  // namespace ff6

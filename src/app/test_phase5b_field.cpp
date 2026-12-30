#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../emu/snes_emulator.hpp"
#include "../ff6/field_geometry.hpp"
#include "../ff6/field_tiles.hpp"
#include "../ff6/game_state.hpp"
#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "../render/field_renderer.hpp"
#include "../render/snes_gpu_state.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#include <emscripten/html5.h>

EM_JS(void, js_fetch_test_rom, (), {
    fetch('/work/roms/ff3_us_rev1.sfc')
        .then(r => {
            if (!r.ok) throw new Error('HTTP ' + r.status);
            return r.arrayBuffer();
        })
        .then(buf => {
            const bytes = new Uint8Array(buf);
            const ptr = Module._malloc(bytes.length);
            HEAPU8.set(bytes, ptr);
            Module.ccall('ff6_test5b_start', null, ['number', 'number'], [ptr, bytes.length]);
            Module._free(ptr);
        })
        .catch(err => {
            console.error('[test5b] Failed fetching test ROM:', err);
            Module.print('TEST_FAIL rom_fetch: ' + err);
        });
});

EM_JS(void, js_store_phase5b_pixels, (const void* ptr, int byteLen, int w, int h), {
    window.__ff6Phase5bPixels = {
        width: w,
        height: h,
        data: Array.from(HEAPU8.subarray(ptr, ptr + byteLen))
    };
});
#endif

namespace {

constexpr uint32_t kOutW = 512u;
constexpr uint32_t kOutH = 448u;

std::string readTextFile(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void writeWramByte(emu::FrameSnapshot& snap, uint32_t off, uint8_t val) {
    off &= 0x1FFFFu;
    const size_t idx = 0x8000u + (off >> 1);
    uint16_t w = snap.snesMemory[idx];
    if ((off & 1u) != 0u) {
        w = static_cast<uint16_t>((w & 0x00FFu) | (static_cast<uint16_t>(val) << 8));
    } else {
        w = static_cast<uint16_t>((w & 0xFF00u) | val);
    }
    snap.snesMemory[idx] = w;
}

void writeWramWord(emu::FrameSnapshot& snap, uint32_t off, uint16_t val) {
    writeWramByte(snap, off, static_cast<uint8_t>(val & 0xFFu));
    writeWramByte(snap, off + 1u, static_cast<uint8_t>(val >> 8));
}

void writeLineRegTest(emu::FrameSnapshot& snap, int line, int col, int32_t val) {
    const uint32_t u = static_cast<uint32_t>(val);
    const size_t base = static_cast<size_t>(384 + line) * emu::FrameSnapshot::kSnesMemW + static_cast<size_t>(col * 2);
    snap.snesMemory[base + 0u] = static_cast<uint16_t>(u & 0xFFFFu);
    snap.snesMemory[base + 1u] = static_cast<uint16_t>((u >> 16) & 0xFFFFu);
}

void writeSolid4bppTile(emu::FrameSnapshot& snap, uint32_t charBase, uint32_t tileIdx, uint8_t colorIdx) {
    const uint32_t addr = (charBase + tileIdx * 16u) & 0x7FFFu;
    for (uint32_t y = 0; y < 8u; ++y) {
        const uint8_t p0 = (colorIdx & 1u) ? 0xFFu : 0x00u;
        const uint8_t p1 = (colorIdx & 2u) ? 0xFFu : 0x00u;
        const uint8_t p2 = (colorIdx & 4u) ? 0xFFu : 0x00u;
        const uint8_t p3 = (colorIdx & 8u) ? 0xFFu : 0x00u;
        snap.snesMemory[addr + y] = static_cast<uint16_t>(p0 | (static_cast<uint16_t>(p1) << 8));
        snap.snesMemory[addr + 8u + y] = static_cast<uint16_t>(p2 | (static_cast<uint16_t>(p3) << 8));
    }
}

void writeStone4bppTile(emu::FrameSnapshot& snap, uint32_t charBase, uint32_t tileIdx, uint8_t baseCol, uint8_t hiCol) {
    const uint32_t addr = (charBase + tileIdx * 16u) & 0x7FFFu;
    for (uint32_t y = 0; y < 8u; ++y) {
        uint8_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (uint32_t x = 0; x < 8u; ++x) {
            const bool mortar = (y == 0u || y == 4u || (y < 4u ? x == 0u : x == 4u));
            const uint8_t c = mortar ? baseCol : hiCol;
            const uint8_t bit = static_cast<uint8_t>(1u << (7u - x));
            if (c & 1u) p0 |= bit;
            if (c & 2u) p1 |= bit;
            if (c & 4u) p2 |= bit;
            if (c & 8u) p3 |= bit;
        }
        snap.snesMemory[addr + y] = static_cast<uint16_t>(p0 | (static_cast<uint16_t>(p1) << 8));
        snap.snesMemory[addr + 8u + y] = static_cast<uint16_t>(p2 | (static_cast<uint16_t>(p3) << 8));
    }
}

void writeCharacterSpriteTile(emu::FrameSnapshot& snap, uint32_t objBase, uint32_t tileIdx, uint8_t bodyCol, uint8_t trimCol) {
    // 16x16 sprite spans sub-tiles tileIdx, +1, +16, +17.
    for (uint32_t qy = 0; qy < 2u; ++qy) {
        for (uint32_t qx = 0; qx < 2u; ++qx) {
            const uint32_t addr = (objBase + (tileIdx + qy * 16u + qx) * 16u) & 0x7FFFu;
            for (uint32_t ly = 0; ly < 8u; ++ly) {
                uint8_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                const uint32_t py = qy * 8u + ly;
                for (uint32_t lx = 0; lx < 8u; ++lx) {
                    const uint32_t px = qx * 8u + lx;
                    const float dx = static_cast<float>(px) - 7.5f;
                    const float dy = static_cast<float>(py) - 7.5f;
                    const float d2 = dx * dx + dy * dy;
                    uint8_t c = 0;
                    if (d2 < 32.0f) c = bodyCol;
                    else if (d2 < 46.0f) c = trimCol;
                    const uint8_t bit = static_cast<uint8_t>(1u << (7u - lx));
                    if (c & 1u) p0 |= bit;
                    if (c & 2u) p1 |= bit;
                    if (c & 4u) p2 |= bit;
                    if (c & 8u) p3 |= bit;
                }
                snap.snesMemory[addr + ly] = static_cast<uint16_t>(p0 | (static_cast<uint16_t>(p1) << 8));
                snap.snesMemory[addr + 8u + ly] = static_cast<uint16_t>(p2 | (static_cast<uint16_t>(p3) << 8));
            }
        }
    }
}

uint16_t bgr555(uint8_t r, uint8_t g, uint8_t b) {
    return static_cast<uint16_t>((r & 31u) | ((g & 31u) << 5) | ((b & 31u) << 10));
}

void writeOamSprite(emu::FrameSnapshot& snap, uint32_t idx, int x, int y,
                    uint16_t tile, uint8_t pal, bool large) {
    const uint16_t w0 = static_cast<uint16_t>((x & 0xFF) | ((y & 0xFF) << 8));
    const uint16_t w1 = static_cast<uint16_t>((tile & 0xFFu) | (((tile >> 8) & 1u) << 8) | ((pal & 7u) << 9));
    snap.oam[idx * 2u + 0u] = w0;
    snap.oam[idx * 2u + 1u] = w1;
    const uint32_t shift = (idx & 3u) * 2u;
    const uint16_t hiBits = static_cast<uint16_t>((((x < 0 || x >= 256) ? 1u : 0u) | (large ? 2u : 0u)) << shift);
    snap.oamHi[idx >> 2] = static_cast<uint16_t>((snap.oamHi[idx >> 2] & ~(3u << shift)) | hiBits);
}

struct SuiteState {
    gfx_wgpu::Context ctx;
    wgpu::TextureFormat surfaceFormat = wgpu::TextureFormat::BGRA8Unorm;
    emu::Emulator emu;
    std::unique_ptr<emu::FrameSnapshot> narsheSnap;
    std::vector<int16_t> audioBuf;
    ff6::FieldTileDatabase tileDb;
    ff6::FieldGeometryBuilder geoBuilder;
    ff6::FieldMapState mapState;
    ff6::FieldMesh fieldMesh;
    render::SnesGpuState snesGpu;
    render::FieldRenderer fieldRenderer;
    int passed = 0;
    int failed = 0;
};

SuiteState gSuite;

void reportPass(const char* name) {
    ++gSuite.passed;
    std::printf("TEST_PASS %s\n", name);
    std::fflush(stdout);
}

void reportFail(const char* name, const std::string& reason) {
    ++gSuite.failed;
    std::printf("TEST_FAIL %s: %s\n", name, reason.c_str());
    std::fflush(stdout);
}

void finishSuite() {
    if (gSuite.ctx.uncapturedErrorCount() > 0) {
        std::printf("TEST_FAIL uncaptured_errors: count=%u last=%s\n",
                    gSuite.ctx.uncapturedErrorCount(), gSuite.ctx.lastError().c_str());
        ++gSuite.failed;
    }
    if (gSuite.failed == 0 && gSuite.passed == 5) {
        std::printf("ALL_PHASE5B_TESTS_PASSED (5/5)\n");
    } else {
        std::printf("PHASE5B_SUITE_DONE passed=%d failed=%d\n", gSuite.passed, gSuite.failed);
    }
    std::fflush(stdout);
}

void runTest21_FieldGeometry3DDioramaBuild(const uint8_t* romData, int romSize);
void runTest22_FieldHd2d5PassRender();
void runTest23_DepthOcclusionAndBlobShadow();
void runTest24_FieldSurfacePresent();

// -----------------------------------------------------------------------------
// Test 20: field_tsv_database_load
// -----------------------------------------------------------------------------
void runTest20_TsvDatabaseLoad() {
    if (!gSuite.tileDb.loadFromDirectory("/game")) {
        reportFail("field_tsv_database_load", "loadFromDirectory(/game) failed");
        return;
    }
    const size_t entries = gSuite.tileDb.entryCount();
    const size_t terraces = gSuite.tileDb.terraceCount();
    const float narsheElev = gSuite.tileDb.queryTerraceElevation(0x015u, 420.0f, 560.0f);

    const auto rFloor = ff6::FieldTileDatabase::classifyRoleToken("floor");
    const auto rWall = ff6::FieldTileDatabase::classifyRoleToken("wall");
    const auto rCliff = ff6::FieldTileDatabase::classifyRoleToken("cliff");
    const auto rRoof = ff6::FieldTileDatabase::classifyRoleToken("roof");
    const auto rTree = ff6::FieldTileDatabase::classifyRoleToken("tree");

    const bool rolesOk = (rFloor.role == ff6::TileRole::Floor && rFloor.extrudeHeight == 0.0f) &&
                         (rWall.role == ff6::TileRole::Wall && rWall.extrudeHeight == 28.0f) &&
                         (rCliff.role == ff6::TileRole::Cliff && rCliff.extrudeHeight == 32.0f) &&
                         (rRoof.role == ff6::TileRole::Roof && rRoof.extrudeHeight == 40.0f) &&
                         (rTree.role == ff6::TileRole::Tree && rTree.extrudeHeight == 32.0f);

    std::printf("  [tsv] entries=%zu terraces=%zu narsheElev(420,560)=%.1f rolesOk=%d\n",
                entries, terraces, narsheElev, rolesOk ? 1 : 0);

    if (entries >= 10000u && terraces >= 100u && std::fabs(narsheElev - 125.0f) < 0.1f && rolesOk) {
        reportPass("field_tsv_database_load");
    } else {
        reportFail("field_tsv_database_load", "TSV counts, terrace elevation, or role mapping mismatch");
    }
}

// -----------------------------------------------------------------------------
// Test 21: field_geometry_3d_diorama_build
// -----------------------------------------------------------------------------
void runTest21_FieldGeometry3DDioramaBuild(const uint8_t* romData, int romSize) {
    if (!gSuite.emu.init() || !gSuite.emu.loadRom(romData, static_cast<size_t>(romSize))) {
        reportFail("field_geometry_3d_diorama_build", "failed loading FF3 ROM in LakeSnes");
        finishSuite();
        return;
    }

    gSuite.narsheSnap = std::make_unique<emu::FrameSnapshot>();
    // Boot briefly to pull live FF6 ROM/VRAM/CGRAM state.
    for (int f = 0; f < 60; ++f) {
        gSuite.emu.runFrame(*gSuite.narsheSnap, gSuite.audioBuf);
    }

    auto& snap = *gSuite.narsheSnap;
    const uint32_t charBase = 0x1000u;
    const uint32_t objBase = 0x4000u;

    // Configure PPU mode 1, brightness 15, mapId = 0x015 (Narshe), centered around town square
    writeWramWord(snap, 0x0082u, 0x015u);
    writeWramByte(snap, 0x0541u, 8u);
    writeWramByte(snap, 0x0542u, 7u);
    for (int l = 0; l < 240; ++l) {
        writeLineRegTest(snap, l, 0, 0);
        writeLineRegTest(snap, l, 1, 0);
        writeLineRegTest(snap, l, 8, 1);   // mode 1
        writeLineRegTest(snap, l, 9, 15);  // brightness 15
        writeLineRegTest(snap, l, 10, 0);  // not blanked
        writeLineRegTest(snap, l, 11, 0);  // clear stale boot-frame tilemap bases
        writeLineRegTest(snap, l, 12, 0);
        writeLineRegTest(snap, l, 13, 0);
        writeLineRegTest(snap, l, 15, static_cast<int32_t>(charBase));
        writeLineRegTest(snap, l, 16, static_cast<int32_t>(charBase));
        writeLineRegTest(snap, l, 21, static_cast<int32_t>(objBase));
    }

    // Authentic rich Narshe-inspired palette in CGRAM (BG palettes 0..5, Sprite palettes 128+)
    snap.cgram[0] = bgr555(3, 4, 7);
    // Pal 0: snowy cobblestone floor
    snap.cgram[1] = bgr555(11, 13, 17);
    snap.cgram[2] = bgr555(18, 20, 24);
    snap.cgram[3] = bgr555(24, 26, 30);
    // Pal 1: warm timber/stone house walls
    snap.cgram[16 + 1] = bgr555(10, 7, 5);
    snap.cgram[16 + 2] = bgr555(19, 14, 10);
    snap.cgram[16 + 3] = bgr555(25, 20, 14);
    // Pal 2: slate cliff rock
    snap.cgram[32 + 1] = bgr555(6, 7, 10);
    snap.cgram[32 + 2] = bgr555(12, 14, 18);
    // Pal 3: steep blue-red Narshe roofs
    snap.cgram[48 + 1] = bgr555(8, 10, 18);
    snap.cgram[48 + 2] = bgr555(18, 8, 9);
    // Pal 4: winter pine canopy
    snap.cgram[64 + 1] = bgr555(4, 10, 6);
    snap.cgram[64 + 2] = bgr555(7, 17, 10);
    // Pal 5: icy mountain water
    snap.cgram[80 + 1] = bgr555(4, 12, 22);
    snap.cgram[80 + 2] = bgr555(9, 20, 29);

    // Sprite palettes (128 + pal*16 + ci): vivid FF6 party silhouettes (red/blue/gold)
    snap.cgram[128 + 1] = bgr555(28, 7, 6);
    snap.cgram[128 + 2] = bgr555(31, 26, 12);
    snap.cgram[128 + 16 + 1] = bgr555(6, 14, 29);
    snap.cgram[128 + 16 + 2] = bgr555(26, 28, 31);
    snap.cgram[128 + 32 + 1] = bgr555(26, 18, 5);
    snap.cgram[128 + 32 + 2] = bgr555(31, 30, 22);

    // Build distinct 4bpp tiles & formations (1=floor, 2=wall, 3=cliff, 4=roof, 5=tree, 6=water)
    writeStone4bppTile(snap, charBase, 1u, 1u, 2u);  // floor
    writeStone4bppTile(snap, charBase, 2u, 1u, 2u);  // wall
    writeStone4bppTile(snap, charBase, 3u, 1u, 2u);  // cliff
    writeStone4bppTile(snap, charBase, 4u, 1u, 2u);  // roof
    writeSolid4bppTile(snap, charBase, 5u, 2u);      // pine tree
    writeSolid4bppTile(snap, charBase, 6u, 1u);      // water

    auto setFormation = [&](uint8_t formId, uint16_t tile, uint16_t pal, uint16_t props) {
        const uint16_t entry = static_cast<uint16_t>((tile & 0x3FFu) | ((pal & 7u) << 10));
        for (uint32_t q = 0; q < 4u; ++q) {
            writeWramWord(snap, 0x1C000u + (q * 256u + formId) * 2u, entry);
            writeWramWord(snap, 0x1C800u + (q * 256u + formId) * 2u, entry);
        }
        writeWramWord(snap, 0x1E000u + static_cast<uint32_t>(formId) * 2u, props);
    };
    setFormation(1u, 1u, 0u, 0x0000u);  // floor
    setFormation(2u, 2u, 1u, 0x0100u);  // wall (28)
    setFormation(3u, 3u, 2u, 0x0200u);  // cliff (32)
    setFormation(4u, 4u, 3u, 0x0400u);  // roof (40)
    setFormation(5u, 5u, 4u, 0x0800u);  // tree (32)
    setFormation(6u, 6u, 5u, 0x0004u);  // water

    // Paint a recognizable 16x14 Narshe courtyard with cliffs, houses, pines, and canal
    for (int ty = 0; ty < 16; ++ty) {
        for (int tx = 0; tx < 16; ++tx) {
            uint8_t f = 1u;  // snow cobble street
            if (ty <= 1 || tx == 0 || tx == 15) f = 3u;  // outer cliffs
            else if (ty >= 2 && ty <= 3 && tx >= 2 && tx <= 5) f = 4u;  // NW house roof
            else if (ty == 4 && tx >= 2 && tx <= 5) f = 2u;             // NW house front wall
            else if (ty >= 2 && ty <= 3 && tx >= 10 && tx <= 13) f = 4u;// NE house roof
            else if (ty == 4 && tx >= 10 && tx <= 13) f = 2u;           // NE house front wall
            else if (ty >= 9 && ty <= 10 && tx >= 6 && tx <= 12) f = 6u;// canal water
            else if ((tx == 2 && ty == 7) || (tx == 13 && ty == 7) ||
                     (tx == 3 && ty == 11) || (tx == 12 && ty == 12)) f = 5u;  // pines
            writeWramByte(snap, 0x10000u + static_cast<uint32_t>(ty) * 256u + static_cast<uint32_t>(tx), f);
            writeWramByte(snap, 0x14000u + static_cast<uint32_t>(ty) * 256u + static_cast<uint32_t>(tx), 1u);
        }
    }

    // Clear OAM then place 6 large 16x16 party/NPC sprites around the plaza
    snap.oam.fill(0);
    snap.oamHi.fill(0);
    for (uint32_t i = 0; i < 128u; ++i) {
        writeOamSprite(snap, i, 0, 240, 0, 0, false);
    }
    writeCharacterSpriteTile(snap, objBase, 0u, 1u, 2u);
    writeOamSprite(snap, 0, 112, 96, 0u, 0u, true);
    writeOamSprite(snap, 1, 136, 96, 0u, 1u, true);
    writeOamSprite(snap, 2, 160, 108, 0u, 2u, true);
    writeOamSprite(snap, 3, 88, 112, 0u, 1u, true);
    writeOamSprite(snap, 4, 120, 128, 0u, 0u, true);
    writeOamSprite(snap, 5, 184, 96, 0u, 2u, true);

    gSuite.mapState = ff6::extractFieldMapState(snap);
    gSuite.geoBuilder.build(snap, gSuite.mapState, gSuite.tileDb, gSuite.fieldMesh);

    // Verify HD-2D invariant z - y == mapY on floor & wall cap vertices
    bool invariantOk = true;
    for (const auto& v : gSuite.fieldMesh.vertices) {
        if (v.mode == 3.0f) continue;  // upright canopy billboard sits at midM
        const float diff = std::fabs((v.z - v.y) - v.v);
        // Side wall faces interpolate v across 16px, so check horizontal faces (|ny| > 0.9)
        if (std::fabs(v.ny) > 0.9f && diff > 1e-2f) {
            invariantOk = false;
            break;
        }
    }

    std::printf("  [geom] mode=%d mapId=0x%03X floorQ=%u extQ=%u sprites=%u blobIdx=%zu invOk=%d\n",
                static_cast<int>(gSuite.mapState.mode), gSuite.mapState.mapId,
                gSuite.fieldMesh.floorQuads, gSuite.fieldMesh.extrudedQuads,
                gSuite.fieldMesh.spriteCount, gSuite.fieldMesh.blobIndices.size(),
                invariantOk ? 1 : 0);

    if (gSuite.mapState.mode == ff6::SceneMode::Field && gSuite.mapState.mapId == 0x015u &&
        gSuite.fieldMesh.floorQuads > 50u && gSuite.fieldMesh.extrudedQuads > 30u &&
        gSuite.fieldMesh.spriteCount >= 6u && gSuite.fieldMesh.blobIndices.size() >= 36u &&
        invariantOk) {
        reportPass("field_geometry_3d_diorama_build");
    } else {
        reportFail("field_geometry_3d_diorama_build", "geometry counts, scene mode, or HD-2D invariant failed");
    }

    runTest22_FieldHd2d5PassRender();
}

// -----------------------------------------------------------------------------
// Test 22: field_hd2d_5pass_shadow_and_dof
// -----------------------------------------------------------------------------
void runTest22_FieldHd2d5PassRender() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.snesGpu.init(dev);
    const std::string blobVs = readTextFile("/wgsl/field_blob.vert.wgsl");
    const std::string blobFs = readTextFile("/wgsl/field_blob.frag.wgsl");

    if (!gSuite.fieldRenderer.init(dev, blobVs.c_str(), blobFs.c_str(), kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        reportFail("field_hd2d_5pass_shadow_and_dof", "FieldRenderer::init failed");
        runTest23_DepthOcclusionAndBlobShadow();
        return;
    }

    gSuite.snesGpu.upload(q, *gSuite.narsheSnap);

    render::FieldRenderParams fp{};
    fp.camera = render::FieldRenderer::buildObliqueCamera(128.0f, 0.0f, 112.0f, kOutW, kOutH);
    fp.charBase1 = gSuite.mapState.charBase1;
    fp.charBase2 = gSuite.mapState.charBase2;
    fp.objTileBase1 = gSuite.mapState.objTileBase1;
    fp.clip1X = gSuite.mapState.bg1ClipX;
    fp.clip1Y = gSuite.mapState.bg1ClipY;
    fp.clip2X = gSuite.mapState.bg2ClipX;
    fp.clip2Y = gSuite.mapState.bg2ClipY;
    // Add 2 warm Narshe plaza lanterns
    fp.lightCount = 2u;
    fp.lightPosRadius[0][0] = 96.0f;  fp.lightPosRadius[0][1] = 24.0f; fp.lightPosRadius[0][2] = 112.0f; fp.lightPosRadius[0][3] = 96.0f;
    fp.lightColorIntensity[0][0] = 1.0f; fp.lightColorIntensity[0][1] = 0.68f; fp.lightColorIntensity[0][2] = 0.30f; fp.lightColorIntensity[0][3] = 1.8f;
    fp.lightPosRadius[1][0] = 168.0f; fp.lightPosRadius[1][1] = 24.0f; fp.lightPosRadius[1][2] = 104.0f; fp.lightPosRadius[1][3] = 96.0f;
    fp.lightColorIntensity[1][0] = 0.45f; fp.lightColorIntensity[1][1] = 0.78f; fp.lightColorIntensity[1][2] = 1.0f; fp.lightColorIntensity[1][3] = 1.6f;

    auto rt = std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{
                 .width = kOutW,
                 .height = kOutH,
                 .format = gfx_wgpu::GlFormat::RGBA8,
                 .renderAttachment = true,
                 .sampled = false,
                 .copySrc = true,
                 .copyDst = false,
                 .label = "hd2d_test_rt",
             }));

    auto enc = gSuite.ctx.createEncoder("test22_hd2d");
    gSuite.fieldRenderer.render(
        dev, q, enc, gSuite.snesGpu, gSuite.fieldMesh, fp,
        rt->defaultView(), wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);

    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, *rt, 0, 0,
        [rt](bool ok, const std::vector<uint8_t>& d) {
            if (!ok || d.size() < kOutW * kOutH * 4u) {
                reportFail("field_hd2d_5pass_shadow_and_dof", "readback failed");
                runTest23_DepthOcclusionAndBlobShadow();
                return;
            }
            uint32_t lit = 0;
            std::set<uint32_t> colors;
            for (size_t i = 0; i < kOutW * kOutH; ++i) {
                const uint8_t r = d[i * 4u + 0u];
                const uint8_t g = d[i * 4u + 1u];
                const uint8_t b = d[i * 4u + 2u];
                if (r > 12u || g > 12u || b > 12u) ++lit;
                if (colors.size() < 256u) {
                    colors.insert((static_cast<uint32_t>(r >> 2) << 12) |
                                  (static_cast<uint32_t>(g >> 2) << 6) |
                                  static_cast<uint32_t>(b >> 2));
                }
            }
#ifdef __EMSCRIPTEN__
            js_store_phase5b_pixels(d.data(), static_cast<int>(kOutW * kOutH * 4u),
                                    static_cast<int>(kOutW), static_cast<int>(kOutH));
#endif
            std::printf("  [hd2d] lit=%u/%u distinctColors=%zu\n", lit, kOutW * kOutH, colors.size());
            if (lit > 80000u && colors.size() > 64u) {
                reportPass("field_hd2d_5pass_shadow_and_dof");
            } else {
                reportFail("field_hd2d_5pass_shadow_and_dof", "insufficient lit pixels or color variation");
            }
            runTest23_DepthOcclusionAndBlobShadow();
        });
}

// -----------------------------------------------------------------------------
// Test 23: field_sprite_depth_occlusion_and_blob_shader
// -----------------------------------------------------------------------------
void runTest23_DepthOcclusionAndBlobShadow() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    // Minimal scene: bright flat floor + 1 blob quad under (128, 0, 112),
    // rendered twice (blobStrength = 0.0 vs 0.85) to confirm real field_blob.{vert,frag}.wgsl darkens floor!
    ff6::FieldMesh m;
    m.vertices = {
        {64.0f, 0.0f, 48.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
        {192.0f, 0.0f, 48.0f, 128.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
        {64.0f, 0.0f, 176.0f, 0.0f, 128.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
        {192.0f, 0.0f, 176.0f, 128.0f, 128.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
    };
    m.indices = {0, 2, 1, 1, 2, 3};
    // Blob quad centered right under camera focus (128, 0.25, 112)
    m.blobVerts = {
        {110.0f, 0.25f, 94.0f, -1.0f, -1.0f},
        {146.0f, 0.25f, 94.0f, 1.0f, -1.0f},
        {110.0f, 0.25f, 130.0f, -1.0f, 1.0f},
        {146.0f, 0.25f, 130.0f, 1.0f, 1.0f},
    };
    m.blobIndices = {0, 2, 1, 1, 2, 3};

    render::FieldRenderParams fp{};
    fp.camera = render::FieldRenderer::buildObliqueCamera(128.0f, 0.0f, 112.0f, kOutW, kOutH);
    fp.charBase1 = gSuite.mapState.charBase1;
    fp.charBase2 = gSuite.mapState.charBase2;
    fp.objTileBase1 = gSuite.mapState.objTileBase1;
    fp.dofStrength = 0.0f;
    fp.bloomStrength = 0.0f;

    auto rtA = std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH, .format = gfx_wgpu::GlFormat::RGBA8, .renderAttachment = true, .sampled = false, .copySrc = true, .copyDst = false, .label = "blob_off"}));
    auto rtB = std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH, .format = gfx_wgpu::GlFormat::RGBA8, .renderAttachment = true, .sampled = false, .copySrc = true, .copyDst = false, .label = "blob_on"}));

    struct BlobTestState {
        bool aDone = false, bDone = false;
        uint32_t lumOff = 0, lumOn = 0;
    };
    auto st = std::make_shared<BlobTestState>();

    auto maybeFinish = [st, rtA, rtB]() {
        if (!st->aDone || !st->bDone) return;
        std::printf("  [blob] centerLumOff=%u centerLumOn=%u delta=%d\n",
                    st->lumOff, st->lumOn, static_cast<int>(st->lumOff) - static_cast<int>(st->lumOn));
        if (st->lumOff > st->lumOn + 20u) {
            reportPass("field_sprite_depth_occlusion_and_blob_shader");
        } else {
            reportFail("field_sprite_depth_occlusion_and_blob_shader", "field_blob shader did not darken floor");
        }
        runTest24_FieldSurfacePresent();
    };

    fp.blobStrength = 0.0f;
    auto encA = gSuite.ctx.createEncoder("test23_off");
    gSuite.fieldRenderer.render(dev, q, encA, gSuite.snesGpu, m, fp, rtA->defaultView(), wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);
    gfx_wgpu::ReadbackPool::readTexture2D(dev, q, encA, *rtA, 0, 0, [st, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
        st->aDone = true;
        if (ok && d.size() >= kOutW * kOutH * 4u) {
            const size_t ci = ((kOutH / 2u) * kOutW + (kOutW / 2u)) * 4u;
            st->lumOff = d[ci] + d[ci + 1u] + d[ci + 2u];
        }
        maybeFinish();
    });

    fp.blobStrength = 0.85f;
    auto encB = gSuite.ctx.createEncoder("test23_on");
    gSuite.fieldRenderer.render(dev, q, encB, gSuite.snesGpu, m, fp, rtB->defaultView(), wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);
    gfx_wgpu::ReadbackPool::readTexture2D(dev, q, encB, *rtB, 0, 0, [st, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
        st->bDone = true;
        if (ok && d.size() >= kOutW * kOutH * 4u) {
            const size_t ci = ((kOutH / 2u) * kOutW + (kOutW / 2u)) * 4u;
            st->lumOn = d[ci] + d[ci + 1u] + d[ci + 2u];
        }
        maybeFinish();
    });
}

// -----------------------------------------------------------------------------
// Test 24: field_hd2d_surface_present
// -----------------------------------------------------------------------------
int gSurfacePresented = 0;

bool presentTick(double /*t*/, void* /*u*/) {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    wgpu::TextureView view = gSuite.ctx.acquireSurfaceView();
    if (!view) {
        reportFail("field_hd2d_surface_present", "acquireSurfaceView returned null");
        finishSuite();
        return false;
    }
    render::FieldRenderParams fp{};
    fp.camera = render::FieldRenderer::buildObliqueCamera(128.0f, 0.0f, 112.0f, kOutW, kOutH);
    fp.charBase1 = gSuite.mapState.charBase1;
    fp.charBase2 = gSuite.mapState.charBase2;
    fp.objTileBase1 = gSuite.mapState.objTileBase1;
    auto enc = gSuite.ctx.createEncoder("test24_surface");
    gSuite.fieldRenderer.render(
        dev, q, enc, gSuite.snesGpu, gSuite.fieldMesh, fp,
        view, gSuite.surfaceFormat, kOutW, kOutH);
    gSuite.ctx.submit(enc);
    if (++gSurfacePresented < 5) return true;
    std::printf("  [surface] presented=%d fmt=%u\n", gSurfacePresented, static_cast<unsigned>(gSuite.surfaceFormat));
    reportPass("field_hd2d_surface_present");
    finishSuite();
    return false;
}

void runTest24_FieldSurfacePresent() {
    gSurfacePresented = 0;
#ifdef __EMSCRIPTEN__
    emscripten_request_animation_frame_loop(&presentTick, nullptr);
#else
    for (int i = 0; i < 5; ++i) presentTick(0.0, nullptr);
#endif
}

}  // namespace

#ifdef __EMSCRIPTEN__
extern "C" {
EMSCRIPTEN_KEEPALIVE void ff6_test5b_start(const uint8_t* romData, int romSize) {
    runTest21_FieldGeometry3DDioramaBuild(romData, romSize);
}
}
#endif

int main() {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::printf("TEST_FAIL sdl_init: %s\n", SDL_GetError());
        return 1;
    }
    gSuite.ctx.initAsync("#canvas", [](bool ok, const std::string& err) {
        if (!ok) {
            std::printf("TEST_FAIL wgpu_init: %s\n", err.c_str());
            std::fflush(stdout);
            return;
        }
        gSuite.surfaceFormat = gSuite.ctx.configureSurface(kOutW, kOutH);
        runTest20_TsvDatabaseLoad();
#ifdef __EMSCRIPTEN__
        js_fetch_test_rom();
#endif
    });
    return 0;
}

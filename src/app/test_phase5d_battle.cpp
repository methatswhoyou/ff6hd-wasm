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
#include "../ff6/battle_state.hpp"
#include "../ff6/game_state.hpp"
#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "../render/battle_renderer.hpp"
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
            Module.ccall('ff6_test5d_start', null, ['number', 'number'], [ptr, bytes.length]);
            Module._free(ptr);
        })
        .catch(err => {
            console.error('[test5d] Failed fetching test ROM:', err);
            Module.print('TEST_FAIL rom_fetch: ' + err);
        });
});

EM_JS(void, js_store_phase5d_pixels, (const void* ptr, int byteLen, int w, int h), {
    window.__ff6Phase5dPixels = {
        width: w,
        height: h,
        data: Array.from(HEAPU8.subarray(ptr, ptr + byteLen))
    };
});
#endif

namespace {

constexpr uint32_t kOutW = 512u;
constexpr uint32_t kOutH = 448u;
constexpr uint32_t kTotalTests = 5u;

std::string readTextFile(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

inline uint16_t packBgr555(int r, int g, int b) {
    r = std::clamp(r, 0, 31);
    g = std::clamp(g, 0, 31);
    b = std::clamp(b, 0, 31);
    return static_cast<uint16_t>(r | (g << 5) | (b << 10));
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

void write4bppTile(emu::FrameSnapshot& snap, uint32_t charBase, uint32_t tileIdx, const std::array<uint8_t, 64>& px) {
    const uint32_t addr = (charBase + tileIdx * 16u) & 0x7FFFu;
    for (uint32_t y = 0; y < 8u; ++y) {
        uint8_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (uint32_t x = 0; x < 8u; ++x) {
            const uint8_t c = px[y * 8u + x];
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

void write2bppTile(emu::FrameSnapshot& snap, uint32_t charBase, uint32_t tileIdx, const std::array<uint8_t, 64>& px) {
    const uint32_t addr = (charBase + tileIdx * 8u) & 0x7FFFu;
    for (uint32_t y = 0; y < 8u; ++y) {
        uint8_t p0 = 0, p1 = 0;
        for (uint32_t x = 0; x < 8u; ++x) {
            const uint8_t c = px[y * 8u + x];
            const uint8_t bit = static_cast<uint8_t>(1u << (7u - x));
            if (c & 1u) p0 |= bit;
            if (c & 2u) p1 |= bit;
        }
        snap.snesMemory[addr + y] = static_cast<uint16_t>(p0 | (static_cast<uint16_t>(p1) << 8));
    }
}

void writeOamSprite(emu::FrameSnapshot& snap, uint32_t i, int x, int y, uint16_t tile, uint8_t pal, bool large) {
    const uint16_t w0 = static_cast<uint16_t>((x & 0xFF) | ((y & 0xFF) << 8));
    const uint16_t w1 = static_cast<uint16_t>((tile & 0x1FFu) | ((pal & 7u) << 9) | (2u << 12));
    snap.oam[i * 2u + 0u] = w0;
    snap.oam[i * 2u + 1u] = w1;
    const uint32_t hiIdx = i >> 2;
    const uint32_t shift = (i & 3u) * 2u;
    const uint16_t mask = static_cast<uint16_t>(3u << shift);
    const uint16_t bits = static_cast<uint16_t>((((x < 0 || x >= 256) ? 1u : 0u) | (large ? 2u : 0u)) << shift);
    snap.oamHi[hiIdx] = static_cast<uint16_t>((snap.oamHi[hiIdx] & ~mask) | bits);
}

void writeHero16x16(emu::FrameSnapshot& snap, uint32_t objBase, uint32_t tileIdx) {
    for (uint32_t sy = 0; sy < 2u; ++sy) {
        for (uint32_t sx = 0; sx < 2u; ++sx) {
            std::array<uint8_t, 64> px{};
            for (uint32_t y = 0; y < 8u; ++y) {
                for (uint32_t x = 0; x < 8u; ++x) {
                    const int gx = static_cast<int>(sx * 8u + x) - 8;
                    const int gy = static_cast<int>(sy * 8u + y) - 8;
                    uint8_t c = 0;
                    if (gy >= -7 && gy <= -3 && std::abs(gx) <= 2) c = 2u; // head
                    else if (gy >= -2 && gy <= 4 && std::abs(gx) <= 4) c = (gy == 0) ? 3u : 1u; // tunic + belt
                    else if (gy >= 5 && gy <= 7 && (std::abs(gx) == 2 || std::abs(gx) == 3)) c = 4u; // boots
                    else if (gy >= -2 && gy <= 1 && gx == -5) c = 3u; // weapon glint
                    px[y * 8u + x] = c;
                }
            }
            write4bppTile(snap, objBase, tileIdx + sy * 16u + sx, px);
        }
    }
}

void writeEnemy16x16(emu::FrameSnapshot& snap, uint32_t objBase, uint32_t tileIdx) {
    for (uint32_t sy = 0; sy < 2u; ++sy) {
        for (uint32_t sx = 0; sx < 2u; ++sx) {
            std::array<uint8_t, 64> px{};
            for (uint32_t y = 0; y < 8u; ++y) {
                for (uint32_t x = 0; x < 8u; ++x) {
                    const int gx = static_cast<int>(sx * 8u + x) - 8;
                    const int gy = static_cast<int>(sy * 8u + y) - 8;
                    uint8_t c = 0;
                    if (gy >= -7 && gy <= 5 && std::abs(gx) <= (6 - std::abs(gy + 1) / 2)) {
                        c = (gy == -4 && (gx == -2 || gx == 2)) ? 3u : ((gy < -2) ? 2u : 1u);
                    } else if (gy >= 6 && gy <= 7 && std::abs(gx) <= 5 && std::abs(gx) >= 2) {
                        c = 4u;
                    }
                    px[y * 8u + x] = c;
                }
            }
            write4bppTile(snap, objBase, tileIdx + sy * 16u + sx, px);
        }
    }
}

void populateSyntheticNarsheBattle(emu::FrameSnapshot& snap) {
    // Clear Field WRAM indicators so extractFieldMapState cleanly enters SceneMode::Battle
    for (uint32_t i = 0; i < 1024u; i += 4u) {
        writeWramByte(snap, 0x10000u + i, 0u);
        writeWramWord(snap, 0x1C000u + i * 2u, 0u);
    }
    writeWramByte(snap, 0x11E0u, 12u);  // Narshe snowfield battle BG
    writeWramWord(snap, 0x11E2u, 1u);   // Guard Leader formation

    const uint32_t bg2Map = 0x1000u;
    const uint32_t bg2Chr = 0x2000u;
    const uint32_t bg3Map = 0x3000u;
    const uint32_t bg3Chr = 0x3800u;
    const uint32_t objBase = 0x5000u;

    for (int line = 0; line < 240; ++line) {
        writeLineRegTest(snap, line, 8, 1);  // Mode 1
        writeLineRegTest(snap, line, 9, 15); // brightness 15
        writeLineRegTest(snap, line, 10, 0); // forcedBlank off
        writeLineRegTest(snap, line, 12, static_cast<int32_t>(bg2Map));
        writeLineRegTest(snap, line, 13, static_cast<int32_t>(bg3Map));
        writeLineRegTest(snap, line, 16, static_cast<int32_t>(bg2Chr));
        writeLineRegTest(snap, line, 17, static_cast<int32_t>(bg3Chr));
        writeLineRegTest(snap, line, 21, static_cast<int32_t>(objBase));
    }

    snap.cgram.fill(0u);
    // BG2 palette 0: Narshe twilight sky & snow-capped peaks
    snap.cgram[0] = packBgr555(2, 3, 9);    // deep midnight zenith
    snap.cgram[1] = packBgr555(4, 6, 15);   // twilight indigo
    snap.cgram[2] = packBgr555(8, 11, 21);  // horizon blue glow
    snap.cgram[3] = packBgr555(16, 19, 27); // mountain snow highlight
    snap.cgram[4] = packBgr555(7, 9, 14);   // mountain cliff slate
    // BG2 palette 1 (base 16): Snow-dusted stone arena floor
    snap.cgram[16 + 0] = packBgr555(13, 16, 22);
    snap.cgram[16 + 1] = packBgr555(17, 20, 26); // snow patch
    snap.cgram[16 + 2] = packBgr555(10, 12, 18); // stone crack
    snap.cgram[16 + 3] = packBgr555(22, 24, 29); // moonlit snow crest
    // BG3 UI palette 2 (base 8 for 2bpp): Classic FF6 royal-blue ATB box
    snap.cgram[8 + 0] = 0u;
    snap.cgram[8 + 1] = packBgr555(2, 4, 17);   // royal blue box fill
    snap.cgram[8 + 2] = packBgr555(28, 29, 31); // crisp white frame / text
    snap.cgram[8 + 3] = packBgr555(9, 26, 12);  // bright green ATB/HP bar
    // BG3 UI palette 3 (base 12 for 2bpp): Gold ATB bar
    snap.cgram[12 + 1] = packBgr555(2, 4, 17);
    snap.cgram[12 + 2] = packBgr555(28, 29, 31);
    snap.cgram[12 + 3] = packBgr555(30, 24, 6);

    // OBJ palettes (base 128)
    // Pal 0: Terra (crimson)
    snap.cgram[128 + 1] = packBgr555(27, 6, 8);
    snap.cgram[128 + 2] = packBgr555(30, 23, 18);
    snap.cgram[128 + 3] = packBgr555(29, 25, 8);
    snap.cgram[128 + 4] = packBgr555(8, 5, 5);
    // Pal 1: Locke (cobalt)
    snap.cgram[144 + 1] = packBgr555(6, 14, 29);
    snap.cgram[144 + 2] = packBgr555(29, 22, 16);
    snap.cgram[144 + 3] = packBgr555(26, 26, 28);
    snap.cgram[144 + 4] = packBgr555(7, 5, 4);
    // Pal 2: Edgar (gold)
    snap.cgram[160 + 1] = packBgr555(27, 21, 5);
    snap.cgram[160 + 2] = packBgr555(30, 24, 18);
    snap.cgram[160 + 3] = packBgr555(8, 16, 28);
    snap.cgram[160 + 4] = packBgr555(8, 6, 4);
    // Pal 3: Sabin (emerald)
    snap.cgram[176 + 1] = packBgr555(6, 22, 10);
    snap.cgram[176 + 2] = packBgr555(30, 22, 16);
    snap.cgram[176 + 3] = packBgr555(28, 22, 9);
    snap.cgram[176 + 4] = packBgr555(9, 5, 4);
    // Pal 4: Guard Leader (bronze/purple armor, glowing yellow eyes)
    snap.cgram[192 + 1] = packBgr555(16, 11, 20);
    snap.cgram[192 + 2] = packBgr555(23, 21, 25);
    snap.cgram[192 + 3] = packBgr555(31, 27, 6);
    snap.cgram[192 + 4] = packBgr555(7, 5, 10);
    // Pal 5: Lobo (ice-wolf blue-grey)
    snap.cgram[208 + 1] = packBgr555(12, 16, 22);
    snap.cgram[208 + 2] = packBgr555(24, 26, 29);
    snap.cgram[208 + 3] = packBgr555(31, 10, 6);
    snap.cgram[208 + 4] = packBgr555(6, 8, 12);

    // BG2 tiles: 0=sky top, 1=sky mid, 2=mountain peak, 3=snowfloor
    std::array<uint8_t, 64> tSkyTop{}, tSkyMid{}, tPeak{}, tFloor{};
    for (uint32_t y = 0; y < 8u; ++y) {
        for (uint32_t x = 0; x < 8u; ++x) {
            const uint32_t i = y * 8u + x;
            tSkyTop[i] = ((x * 7u + y * 13u) % 29u == 0u) ? 3u : 0u; // faint stars!
            tSkyMid[i] = (y >= 4u) ? 2u : 1u;
            tPeak[i] = (y < (x < 4u ? 4u - x : x - 3u)) ? 1u : ((y < 4u) ? 3u : 4u);
            tFloor[i] = ((x == 0u && y < 4u) || y == 7u) ? 2u : (((x + y) % 5u == 0u) ? 3u : (((x * 3u + y) % 4u == 0u) ? 1u : 0u));
        }
    }
    write4bppTile(snap, bg2Chr, 0u, tSkyTop);
    write4bppTile(snap, bg2Chr, 1u, tSkyMid);
    write4bppTile(snap, bg2Chr, 2u, tPeak);
    write4bppTile(snap, bg2Chr, 3u, tFloor);

    for (uint32_t ty = 0; ty < 32u; ++ty) {
        for (uint32_t tx = 0; tx < 32u; ++tx) {
            uint16_t e = 0u;
            if (ty < 4u) e = 0u;
            else if (ty < 7u) e = 1u;
            else if (ty < 9u) e = 2u;
            else e = static_cast<uint16_t>(3u | (1u << 10)); // palette 1 snowfloor
            snap.snesMemory[bg2Map + ty * 32u + tx] = e;
        }
    }

    // BG3 2bpp UI tiles: 0=empty, 1=blue fill, 2=top border, 3=bottom border, 4=left/right border, 5=bar fill
    std::array<uint8_t, 64> uEmpty{}, uFill{}, uTop{}, uBot{}, uSide{}, uBar{};
    uFill.fill(1u);
    for (uint32_t y = 0; y < 8u; ++y) {
        for (uint32_t x = 0; x < 8u; ++x) {
            const uint32_t i = y * 8u + x;
            uTop[i] = (y == 1u || y == 2u) ? 2u : ((y > 2u) ? 1u : 0u);
            uBot[i] = (y == 5u || y == 6u) ? 2u : ((y < 5u) ? 1u : 0u);
            uSide[i] = (x == 1u || x == 2u || x == 5u || x == 6u) ? 2u : 1u;
            uBar[i] = (y >= 2u && y <= 5u) ? 3u : 1u;
        }
    }
    write2bppTile(snap, bg3Chr, 0u, uEmpty);
    write2bppTile(snap, bg3Chr, 1u, uFill);
    write2bppTile(snap, bg3Chr, 2u, uTop);
    write2bppTile(snap, bg3Chr, 3u, uBot);
    write2bppTile(snap, bg3Chr, 4u, uSide);
    write2bppTile(snap, bg3Chr, 5u, uBar);

    for (uint32_t ty = 0; ty < 32u; ++ty) {
        for (uint32_t tx = 0; tx < 32u; ++tx) {
            uint16_t e = 0u;
            if (ty >= 20u && ty <= 27u && tx >= 1u && tx <= 30u) {
                uint16_t tile = 1u;
                uint16_t pal = 2u;
                if (ty == 20u) tile = 2u;
                else if (ty == 27u) tile = 3u;
                else if (tx == 1u || tx == 10u || tx == 30u) tile = 4u;
                else if (tx >= 22u && tx <= 28u && (ty == 21u || ty == 23u || ty == 25u || ty == 26u)) {
                    tile = 5u;
                    pal = (ty == 23u || ty == 26u) ? 3u : 2u;
                }
                e = static_cast<uint16_t>(tile | (pal << 10));
            }
            snap.snesMemory[bg3Map + ty * 32u + tx] = e;
        }
    }

    // Write Hero (tile 0) & Enemy (tile 2) 16x16 sprites + place 4 Party + 2 Enemies
    writeHero16x16(snap, objBase, 0u);
    writeEnemy16x16(snap, objBase, 2u);
    snap.oam.fill(0u);
    snap.oamHi.fill(0u);
    for (uint32_t i = 0; i < 128u; ++i) writeOamSprite(snap, i, 0, 240, 0, 0, false);
    // 4 Party heroes on right side (screenX >= 152)
    writeOamSprite(snap, 0, 184, 88,  0u, 0u, true); // Terra
    writeOamSprite(snap, 1, 198, 102, 0u, 1u, true); // Locke
    writeOamSprite(snap, 2, 186, 118, 0u, 2u, true); // Edgar
    writeOamSprite(snap, 3, 210, 128, 0u, 3u, true); // Sabin
    // 2 Enemies on left side
    writeOamSprite(snap, 4, 62,  96,  2u, 4u, true); // Guard Leader
    writeOamSprite(snap, 5, 92,  118, 2u, 5u, true); // Lobo
}

struct SuiteState {
    gfx_wgpu::Context ctx;
    emu::Emulator emu;
    std::unique_ptr<emu::FrameSnapshot> snap;
    std::vector<int16_t> audioBuf;
    ff6::FieldMapState fieldState;
    ff6::BattleSceneState battleState;
    render::SnesGpuState snesGpu;
    render::BattleRenderer battleRenderer;
    wgpu::TextureFormat surfaceFormat = wgpu::TextureFormat::BGRA8Unorm;
    uint32_t passed = 0;
    uint32_t failed = 0;
    uint32_t completed = 0;
};

SuiteState gSuite;

void reportPass(const char* name) {
    ++gSuite.passed;
    ++gSuite.completed;
    std::printf("TEST_PASS %s\n", name);
    std::fflush(stdout);
}

void reportFail(const char* name, const std::string& reason) {
    ++gSuite.failed;
    ++gSuite.completed;
    std::printf("TEST_FAIL %s: %s\n", name, reason.c_str());
    std::fflush(stdout);
}

void finishSuite() {
    const uint32_t errs = gSuite.ctx.uncapturedErrorCount();
    if (gSuite.failed == 0 && gSuite.passed == kTotalTests && errs == 0) {
        std::printf("ALL_PHASE5D_TESTS_PASSED (%u/%u)\n", gSuite.passed, kTotalTests);
    } else {
        std::printf("PHASE5D_SUITE_DONE passed=%u failed=%u wgpuErrors=%u\n",
                    gSuite.passed, gSuite.failed, errs);
    }
    std::fflush(stdout);
}

void runTest31_BattleHd2dSceneRender();
void runTest32_BlobShadowAndGlowDelta();
void runTest33_ElementalSpellsAndFrost();
void runTest34_BattleSurfacePresent();

// -----------------------------------------------------------------------------
// Test 30: battle_state_detection_and_actor_extraction
// -----------------------------------------------------------------------------
void runTest30_BattleStateDetection(const uint8_t* romData, int romSize) {
    gSuite.emu.init();
    if (!gSuite.emu.loadRom(romData, static_cast<size_t>(romSize))) {
        reportFail("battle_state_detection_and_actor_extraction", "LakeSnes rejected ROM");
        finishSuite();
        return;
    }

    gSuite.snap = std::make_unique<emu::FrameSnapshot>();
    gSuite.emu.runFrame(*gSuite.snap, gSuite.audioBuf);
    populateSyntheticNarsheBattle(*gSuite.snap);

    gSuite.fieldState = ff6::extractFieldMapState(*gSuite.snap);
    gSuite.battleState = ff6::extractBattleState(*gSuite.snap, gSuite.fieldState);

    uint32_t party = 0, enemies = 0;
    for (const auto& a : gSuite.battleState.actors) {
        if (a.isParty) ++party;
        else ++enemies;
    }

    std::printf("  [battle] mode=%d bgId=%u form=%u actors=%zu party=%u enemies=%u\n",
                static_cast<int>(gSuite.fieldState.mode), gSuite.battleState.battleBgId,
                gSuite.battleState.formationId, gSuite.battleState.actors.size(), party, enemies);

    if (gSuite.fieldState.mode == ff6::SceneMode::Battle &&
        gSuite.battleState.battleBgId == 12u &&
        gSuite.battleState.formationId == 1u &&
        gSuite.battleState.actors.size() >= 6u &&
        party == 4u && enemies >= 2u) {
        reportPass("battle_state_detection_and_actor_extraction");
    } else {
        reportFail("battle_state_detection_and_actor_extraction", "battle mode or actor extraction mismatch");
    }

    runTest31_BattleHd2dSceneRender();
}

// -----------------------------------------------------------------------------
// Test 31: battle_hd2d_stage_actors_shafts_particles
// -----------------------------------------------------------------------------
void runTest31_BattleHd2dSceneRender() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.snesGpu.init(dev);
    gSuite.snesGpu.upload(q, *gSuite.snap);

    const std::string fsVert   = readTextFile("/wgsl/common_fullscreen.vert.wgsl");
    const std::string bBlobV   = readTextFile("/wgsl/battle_blob.vert.wgsl");
    const std::string bBlobF   = readTextFile("/wgsl/battle_blob.frag.wgsl");
    const std::string bShaftV  = readTextFile("/wgsl/battle_stage_shaft.vert.wgsl");
    const std::string bShaftF  = readTextFile("/wgsl/battle_stage_shaft.frag.wgsl");
    const std::string bPartV   = readTextFile("/wgsl/battle_particle.vert.wgsl");
    const std::string bPartF   = readTextFile("/wgsl/battle_particle.frag.wgsl");
    const std::string bSpellV  = readTextFile("/wgsl/battle_spell.vert.wgsl");
    const std::string bSpellF  = readTextFile("/wgsl/battle_spell_elemental.frag.wgsl");
    const std::string bFrostF  = readTextFile("/wgsl/battle_frost.frag.wgsl");
    const std::string bGlowF   = readTextFile("/wgsl/fx_glow.frag.wgsl");

    render::BattleShaderSources srcs{};
    srcs.fullscreenVert     = fsVert.c_str();
    srcs.blobVert           = bBlobV.c_str();
    srcs.blobFrag           = bBlobF.c_str();
    srcs.shaftVert          = bShaftV.c_str();
    srcs.shaftFrag          = bShaftF.c_str();
    srcs.particleVert       = bPartV.c_str();
    srcs.particleFrag       = bPartF.c_str();
    srcs.spellVert          = bSpellV.c_str();
    srcs.spellElementalFrag = bSpellF.c_str();
    srcs.frostFrag          = bFrostF.c_str();
    srcs.glowFrag           = bGlowF.c_str();

    if (!gSuite.battleRenderer.init(dev, srcs, kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        reportFail("battle_hd2d_stage_actors_shafts_particles", "BattleRenderer::init failed");
        finishSuite();
        return;
    }

    // Add dramatic Thunder lighting & spell FX hitting Guard Leader on the left
    gSuite.battleState.lights.clear();
    gSuite.battleState.lights.push_back({{-56.0f, 28.0f, 12.0f, 115.0f}, {0.62f, 0.86f, 1.0f, 2.2f}});
    gSuite.battleState.lights.push_back({{ 78.0f, 26.0f, 16.0f,  95.0f}, {1.0f, 0.78f, 0.48f, 1.1f}});
    gSuite.battleState.spell.active = true;
    gSuite.battleState.spell.kind = 11; // Thunder lightning arcs
    gSuite.battleState.spell.style = 0;
    gSuite.battleState.spell.centerPx[0] = 74.0f;
    gSuite.battleState.spell.centerPx[1] = 98.0f;
    gSuite.battleState.spell.color[0] = 0.65f;
    gSuite.battleState.spell.color[1] = 0.88f;
    gSuite.battleState.spell.color[2] = 1.0f;
    gSuite.battleState.spell.time = 0.8f;
    gSuite.battleState.spell.frame = 10.0f;
    gSuite.battleState.spell.size = 1.5f;
    gSuite.battleState.spell.frostActive = false;

    render::BattleRenderParams bp{};
    bp.camera = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
    bp.time = 1.2f;
    bp.shafts.push_back({{-90.0f, 125.0f, -68.0f}, {-40.0f, 0.0f, 25.0f}, {0.22f, 0.30f, 0.55f}});
    bp.shafts.push_back({{ 55.0f, 125.0f, -68.0f}, { 95.0f, 0.0f, 22.0f}, {0.16f, 0.22f, 0.42f}});
    bp.glows.push_back({148.0f, 192.0f, 92.0f, 210.0f, {0.45f, 0.78f, 1.0f}, 120.0f});

    auto rt = std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH, .format = gfx_wgpu::GlFormat::RGBA8,
                                   .renderAttachment = true, .sampled = false, .copySrc = true, .copyDst = false,
                                   .label = "battle_test31_rt"}));

    auto enc = gSuite.ctx.createEncoder("test31_battle");
    gSuite.battleRenderer.render(
        dev, q, enc, gSuite.snesGpu, gSuite.battleState, bp, rt->defaultView(),
        wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);

    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, *rt, 0, 0,
        [rt](bool ok, const std::vector<uint8_t>& d) {
            if (!ok || d.size() < kOutW * kOutH * 4u) {
                reportFail("battle_hd2d_stage_actors_shafts_particles", "readback failed");
                runTest32_BlobShadowAndGlowDelta();
                return;
            }
            uint32_t lit = 0, uiBlue = 0;
            std::set<uint32_t> colors;
            for (uint32_t y = 0; y < kOutH; ++y) {
                for (uint32_t x = 0; x < kOutW; ++x) {
                    const size_t i = (static_cast<size_t>(y) * kOutW + x) * 4u;
                    const uint8_t r = d[i], g = d[i + 1u], b = d[i + 2u];
                    if (r > 10u || g > 10u || b > 10u) ++lit;
                    if (y >= 320u && b > r + 40u && b > g + 20u) ++uiBlue;
                    if (colors.size() < 512u) {
                        colors.insert((static_cast<uint32_t>(r >> 2) << 12) |
                                      (static_cast<uint32_t>(g >> 2) << 6) |
                                      static_cast<uint32_t>(b >> 2));
                    }
                }
            }
#ifdef __EMSCRIPTEN__
            js_store_phase5d_pixels(d.data(), static_cast<int>(kOutW * kOutH * 4u),
                                    static_cast<int>(kOutW), static_cast<int>(kOutH));
#endif
            std::printf("  [battle_render] lit=%u/%u distinct=%zu uiBlue=%u\n",
                        lit, kOutW * kOutH, colors.size(), uiBlue);
            if (lit > 180000u && colors.size() > 128u && uiBlue > 8000u) {
                reportPass("battle_hd2d_stage_actors_shafts_particles");
            } else {
                reportFail("battle_hd2d_stage_actors_shafts_particles", "insufficient lit pixels, colors, or UI blue");
            }
            runTest32_BlobShadowAndGlowDelta();
        });
}

// -----------------------------------------------------------------------------
// Test 32: battle_blob_shadow_and_glow_fx_delta
// -----------------------------------------------------------------------------
struct Test32State {
    uint32_t done = 0;
    uint32_t lumBlobOff = 0, lumBlobOn = 0;
    uint32_t lumGlowOff = 0, lumGlowOn = 0;
};

void runTest32_BlobShadowAndGlowDelta() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    auto st = std::make_shared<Test32State>();

    // Minimal arena with one central actor at (0, 0, 0) for blob test & glow orb at center
    ff6::BattleSceneState mini = gSuite.battleState;
    mini.actors.clear();
    mini.actors.push_back({{0.0f, 0.0f, 0.0f}, 24.0f, 28.0f, 120, 100, 0u, 0u, false, false, true, true});
    mini.spell.active = false;
    mini.lights.clear();

    auto makeRt = [&](const char* label) {
        return std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
            dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH, .format = gfx_wgpu::GlFormat::RGBA8,
                                       .renderAttachment = true, .sampled = false, .copySrc = true, .copyDst = false,
                                       .label = label}));
    };
    auto rtB0 = makeRt("t32_b0"), rtB1 = makeRt("t32_b1");
    auto rtG0 = makeRt("t32_g0"), rtG1 = makeRt("t32_g1");

    auto checkDone = [st, rtB0, rtB1, rtG0, rtG1]() {
        if (++st->done < 4u) return;
        const int blobDelta = static_cast<int>(st->lumBlobOff) - static_cast<int>(st->lumBlobOn);
        const int glowDelta = static_cast<int>(st->lumGlowOn) - static_cast<int>(st->lumGlowOff);
        std::printf("  [fx_delta] blobOff=%u blobOn=%u blobDelta=%d | glowOff=%u glowOn=%u glowDelta=%d\n",
                    st->lumBlobOff, st->lumBlobOn, blobDelta, st->lumGlowOff, st->lumGlowOn, glowDelta);
        if (blobDelta > 15 && glowDelta > 20) {
            reportPass("battle_blob_shadow_and_glow_fx_delta");
        } else {
            reportFail("battle_blob_shadow_and_glow_fx_delta", "blob darkening or glow brightening below threshold");
        }
        runTest33_ElementalSpellsAndFrost();
    };

    auto sumBox = [](const std::vector<uint8_t>& d, uint32_t cx, uint32_t cy, int r) -> uint32_t {
        uint32_t sum = 0, cnt = 0;
        for (int dy = -r; dy <= r; ++dy) {
            for (int dx = -r; dx <= r; ++dx) {
                const uint32_t x = static_cast<uint32_t>(std::clamp(int(cx) + dx, 0, int(kOutW) - 1));
                const uint32_t y = static_cast<uint32_t>(std::clamp(int(cy) + dy, 0, int(kOutH) - 1));
                const size_t i = (static_cast<size_t>(y) * kOutW + x) * 4u;
                sum += d[i] + d[i + 1u] + d[i + 2u];
                ++cnt;
            }
        }
        return cnt ? sum / cnt : 0u;
    };

    auto runCase = [&](const char* label, bool blobs, bool glows,
                       const std::shared_ptr<gfx_wgpu::Texture>& rt, uint32_t cx, uint32_t cy, uint32_t* outLum) {
        render::BattleRenderParams bp{};
        bp.camera = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
        bp.enableBlobs = blobs;
        bp.enableShafts = false;
        bp.enableParticles = false;
        bp.enableGlows = glows;
        bp.enableUiOverlay = false;
        if (glows) {
            bp.glows.push_back({static_cast<float>(cx), static_cast<float>(cy), 96.0f, 180.0f, {1.2f, 1.0f, 0.5f}, 200.0f});
        }
        auto enc = gSuite.ctx.createEncoder(label);
        gSuite.battleRenderer.render(dev, q, enc, gSuite.snesGpu, mini, bp, rt->defaultView(),
                                     wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);
        gfx_wgpu::ReadbackPool::readTexture2D(dev, q, enc, *rt, 0, 0,
            [outLum, cx, cy, sumBox, checkDone](bool ok, const std::vector<uint8_t>& d) {
                if (ok && d.size() >= kOutW * kOutH * 4u) *outLum = sumBox(d, cx, cy, 4);
                checkDone();
            });
    };

    const render::BattleCamera cam = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
    const float bx = 0.0f, by = 0.25f, bz = 5.0f;
    const float cxClip = cam.viewProj[0] * bx + cam.viewProj[4] * by + cam.viewProj[8]  * bz + cam.viewProj[12];
    const float cyClip = cam.viewProj[1] * bx + cam.viewProj[5] * by + cam.viewProj[9]  * bz + cam.viewProj[13];
    const float cwClip = cam.viewProj[3] * bx + cam.viewProj[7] * by + cam.viewProj[11] * bz + cam.viewProj[15];
    const uint32_t blobPxX = static_cast<uint32_t>(std::clamp((cxClip / cwClip * 0.5f + 0.5f) * kOutW, 0.0f, float(kOutW - 1)));
    const uint32_t blobPxY = static_cast<uint32_t>(std::clamp((0.5f - cyClip / cwClip * 0.5f) * kOutH, 0.0f, float(kOutH - 1)));

    runCase("t32_b0", false, false, rtB0, blobPxX, blobPxY, &st->lumBlobOff);
    runCase("t32_b1", true,  false, rtB1, blobPxX, blobPxY, &st->lumBlobOn);
    runCase("t32_g0", false, false, rtG0, 256u, 170u, &st->lumGlowOff);
    runCase("t32_g1", false, true,  rtG1, 256u, 170u, &st->lumGlowOn);
}

// -----------------------------------------------------------------------------
// Test 33: battle_elemental_spells_and_frost_vfx
// -----------------------------------------------------------------------------
struct Test33State {
    uint32_t done = 0;
    std::vector<uint8_t> basePx, thundPx, blizPx, firePx;
};

void runTest33_ElementalSpellsAndFrost() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    auto st = std::make_shared<Test33State>();

    auto makeRt = [&](const char* label) {
        return std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
            dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH, .format = gfx_wgpu::GlFormat::RGBA8,
                                       .renderAttachment = true, .sampled = false, .copySrc = true, .copyDst = false,
                                       .label = label}));
    };
    auto rt0 = makeRt("t33_base"), rt1 = makeRt("t33_thund"), rt2 = makeRt("t33_bliz"), rt3 = makeRt("t33_fire");

    auto checkDone = [st, rt0, rt1, rt2, rt3]() {
        if (++st->done < 4u) return;
        auto countDiff = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) -> uint32_t {
            if (a.size() != b.size()) return 0u;
            uint32_t diff = 0u;
            for (size_t i = 0; i < a.size(); i += 4u) {
                const int d = std::abs(int(a[i]) - int(b[i])) +
                              std::abs(int(a[i + 1u]) - int(b[i + 1u])) +
                              std::abs(int(a[i + 2u]) - int(b[i + 2u]));
                if (d > 10) ++diff;
            }
            return diff;
        };
        const uint32_t dT = countDiff(st->basePx, st->thundPx);
        const uint32_t dB = countDiff(st->basePx, st->blizPx);
        const uint32_t dF = countDiff(st->basePx, st->firePx);
        std::printf("  [spells] diffThunder=%u diffBlizzard=%u diffFire=%u\n", dT, dB, dF);
        if (dT > 500u && dB > 4000u && dF > 1500u) {
            reportPass("battle_elemental_spells_and_frost_vfx");
        } else {
            reportFail("battle_elemental_spells_and_frost_vfx", "spell VFX pixel delta below threshold");
        }
        runTest34_BattleSurfacePresent();
    };

    auto runSpell = [&](const char* label, bool active, int32_t kind, bool frost,
                        float r, float g, float b, const std::shared_ptr<gfx_wgpu::Texture>& rt,
                        std::vector<uint8_t>* outPx) {
        ff6::BattleSceneState bs = gSuite.battleState;
        bs.spell.active = active;
        bs.spell.kind = kind;
        bs.spell.frostActive = frost;
        bs.spell.color[0] = r; bs.spell.color[1] = g; bs.spell.color[2] = b;
        bs.spell.frame = (kind == 10) ? 45.0f : 14.0f;
        bs.spell.size = (kind == 11) ? 1.5f : 1.0f;
        bs.spell.time = 1.0f;
        render::BattleRenderParams bp{};
        bp.camera = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
        bp.enableShafts = false;
        bp.enableParticles = false;
        bp.enableGlows = false;
        auto enc = gSuite.ctx.createEncoder(label);
        gSuite.battleRenderer.render(dev, q, enc, gSuite.snesGpu, bs, bp, rt->defaultView(),
                                     wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);
        gfx_wgpu::ReadbackPool::readTexture2D(dev, q, enc, *rt, 0, 0,
            [outPx, checkDone](bool ok, const std::vector<uint8_t>& d) {
                if (ok && d.size() >= kOutW * kOutH * 4u) *outPx = d;
                checkDone();
            });
    };

    runSpell("t33_base",  false, 0,  false, 1.0f, 1.0f, 1.0f, rt0, &st->basePx);
    runSpell("t33_thund", true,  11, false, 0.65f, 0.88f, 1.0f, rt1, &st->thundPx);
    runSpell("t33_bliz",  true,  10, true,  0.55f, 0.85f, 1.0f, rt2, &st->blizPx);
    runSpell("t33_fire",  true,  9,  false, 1.0f, 0.45f, 0.15f, rt3, &st->firePx);
}

// -----------------------------------------------------------------------------
// Test 34: battle_hd2d_surface_present
// -----------------------------------------------------------------------------
int gSurfacePresented = 0;

bool presentTick(double /*t*/, void* /*u*/) {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    wgpu::TextureView view = gSuite.ctx.acquireSurfaceView();
    if (!view) {
        reportFail("battle_hd2d_surface_present", "acquireSurfaceView returned null");
        finishSuite();
        return false;
    }
    gSuite.battleState.spell.time += 0.08f;
    render::BattleRenderParams bp{};
    bp.camera = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
    bp.time = gSuite.battleState.spell.time;
    bp.shafts.push_back({{-90.0f, 125.0f, -68.0f}, {-40.0f, 0.0f, 25.0f}, {0.22f, 0.30f, 0.55f}});
    bp.glows.push_back({148.0f, 192.0f, 92.0f, 210.0f, {0.45f, 0.78f, 1.0f}, 120.0f});

    auto enc = gSuite.ctx.createEncoder("test34_surface");
    gSuite.battleRenderer.render(
        dev, q, enc, gSuite.snesGpu, gSuite.battleState, bp, view, gSuite.surfaceFormat, kOutW, kOutH);
    gSuite.ctx.submit(enc);

    if (++gSurfacePresented < 5) return true;
    std::printf("  [surface] presented=%d fmt=%u\n", gSurfacePresented, static_cast<unsigned>(gSuite.surfaceFormat));
    if (gSuite.ctx.uncapturedErrorCount() == 0) {
        reportPass("battle_hd2d_surface_present");
    } else {
        reportFail("battle_hd2d_surface_present", "uncaptured WebGPU errors occurred");
    }
    finishSuite();
    return false;
}

void runTest34_BattleSurfacePresent() {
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
EMSCRIPTEN_KEEPALIVE void ff6_test5d_start(const uint8_t* romData, int romSize) {
    runTest30_BattleStateDetection(romData, romSize);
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
#ifdef __EMSCRIPTEN__
        js_fetch_test_rom();
#endif
    });
    return 0;
}

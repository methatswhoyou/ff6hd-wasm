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
#include "../ff6/game_state.hpp"
#include "../ff6/world_state.hpp"
#include "../gfx_wgpu/terrain_lod_wgpu.hpp"
#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "../render/snes_gpu_state.hpp"
#include "../render/world_renderer.hpp"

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
            Module.ccall('ff6_test5c_start', null, ['number', 'number'], [ptr, bytes.length]);
            Module._free(ptr);
        })
        .catch(err => {
            console.error('[test5c] Failed fetching test ROM:', err);
            Module.print('TEST_FAIL rom_fetch: ' + err);
        });
});

EM_JS(void, js_store_phase5c_pixels, (const void* ptr, int byteLen, int w, int h), {
    window.__ff6Phase5cPixels = {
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

float halfToFloat(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t f = 0;
    if (e == 0u) {
        if (m == 0u) {
            f = s << 31;
        } else {
            uint32_t mant = m;
            int exp = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            f = (s << 31) | (static_cast<uint32_t>(exp + 127) << 23) | (mant << 13);
        }
    } else if (e == 31u) {
        f = (s << 31) | 0x7F800000u | (m << 13);
    } else {
        f = (s << 31) | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, 4);
    return out;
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

void writeMode7Char(emu::FrameSnapshot& snap, uint32_t ch, const std::array<uint8_t, 64>& px) {
    for (uint32_t y = 0; y < 8u; ++y) {
        for (uint32_t x = 0; x < 8u; ++x) {
            const uint32_t addr = (ch * 64u + y * 8u + x) & 0x7FFFu;
            const uint16_t lo = snap.snesMemory[addr] & 0x00FFu;
            snap.snesMemory[addr] = static_cast<uint16_t>(lo | (static_cast<uint16_t>(px[y * 8u + x]) << 8));
        }
    }
}

void writeMode7Tile(emu::FrameSnapshot& snap, uint32_t tileId, uint8_t ch0, uint8_t ch1, uint8_t ch2, uint8_t ch3) {
    writeWramByte(snap, 0x6F50u + tileId * 4u + 0u, ch0);
    writeWramByte(snap, 0x6F50u + tileId * 4u + 1u, ch1);
    writeWramByte(snap, 0x6F50u + tileId * 4u + 2u, ch2);
    writeWramByte(snap, 0x6F50u + tileId * 4u + 3u, ch3);
}

void writeAirshipSprite16x16(emu::FrameSnapshot& snap, uint32_t objBase, uint32_t tileIdx) {
    // Minimal crisp 16x16 silhouette: white sails (color 1), gold trim (color 2), brown hull (color 3), red rudder (color 4)
    for (uint32_t sy = 0; sy < 2u; ++sy) {
        for (uint32_t sx = 0; sx < 2u; ++sx) {
            const uint32_t t = tileIdx + sy * 16u + sx;
            const uint32_t addr = (objBase + t * 16u) & 0x7FFFu;
            for (uint32_t y = 0; y < 8u; ++y) {
                uint8_t p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                for (uint32_t x = 0; x < 8u; ++x) {
                    const int gx = static_cast<int>(sx * 8u + x) - 8;
                    const int gy = static_cast<int>(sy * 8u + y) - 8;
                    uint8_t c = 0;
                    if (gy >= -6 && gy <= -1 && std::abs(gx) <= (6 + gy)) {
                        c = 1u; // white sail / upper wing
                    } else if (gy >= 0 && gy <= 3 && std::abs(gx) <= 7) {
                        c = (gy == 1) ? 2u : 3u; // gold stripe on wood hull
                    } else if (gy == 4 && std::abs(gx) <= 4) {
                        c = 4u; // crimson keel
                    } else if (gy == -1 && std::abs(gx) == 6) {
                        c = 2u;
                    }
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
    }
}

void populateSyntheticWorld(emu::FrameSnapshot& snap) {
    // Mode 7 World of Balance centered at tile (128, 128) = world pixel (2048, 2048).
    writeWramWord(snap, 0x0082u, 0u);  // mapId = 0 (World of Balance)
    writeWramByte(snap, 0x1F60u, 128u);
    writeWramByte(snap, 0x1F61u, 128u);
    writeWramByte(snap, 0x1F64u, 0x02u); // Airship
    writeWramByte(snap, 0x00E2u, 48u);   // altitude

    const uint32_t objBase = 0x4000u;
    for (int line = 0; line < 240; ++line) {
        writeLineRegTest(snap, line, 8, 7);   // Mode 7
        writeLineRegTest(snap, line, 9, 15);  // brightness = 15
        writeLineRegTest(snap, line, 10, 0);  // forcedBlank = false
        writeLineRegTest(snap, line, 21, static_cast<int32_t>(objBase));
        // Mode 7 matrix A,B,C,D,X,Y,H,V (slight perspective tilt)
        writeLineRegTest(snap, line, 24, 180 + line);
        writeLineRegTest(snap, line, 25, 0);
        writeLineRegTest(snap, line, 26, 0);
        writeLineRegTest(snap, line, 27, 256);
        writeLineRegTest(snap, line, 28, 2048);
        writeLineRegTest(snap, line, 29, 2048);
        writeLineRegTest(snap, line, 30, 0);
        writeLineRegTest(snap, line, 31, 0);
    }

    // CGRAM palette carefully tuned to match world_state.cpp classification rules:
    // Water: b > r+0.14 && b > g+0.04
    // Tree:  g > r+0.08 && g > b+0.08 && g < 0.62
    // Rock:  neutral bright (r+g+b > 0.72) or rocky brown
    // Ground: everything else (meadow grass / golden desert)
    snap.cgram.fill(0u);
    snap.cgram[0]  = packBgr555(1, 5, 16);   // deep ocean (water)
    snap.cgram[1]  = packBgr555(2, 8, 22);   // ocean wave (water)
    snap.cgram[2]  = packBgr555(4, 15, 25);  // turquoise shallows (water)
    snap.cgram[3]  = packBgr555(7, 20, 27);  // shore foam (water)

    snap.cgram[10] = packBgr555(10, 22, 9);  // bright meadow grass (g=0.71 >= 0.62 -> ground!)
    snap.cgram[11] = packBgr555(13, 25, 11); // sunlit grass (ground)
    snap.cgram[12] = packBgr555(8, 20, 7);   // darker plains (g=0.64 >= 0.62 -> ground)

    snap.cgram[20] = packBgr555(3, 12, 4);   // deep pine (tree!)
    snap.cgram[21] = packBgr555(4, 15, 5);   // forest canopy (tree!)
    snap.cgram[22] = packBgr555(2, 9, 3);    // forest shade (tree!)

    snap.cgram[0x1d] = packBgr555(3, 12, 26); // cascade blue (world/water.glsl)
    snap.cgram[0x1e] = packBgr555(2, 10, 24); // deep sea swell blue (world/water.glsl)

    snap.cgram[60] = packBgr555(16, 14, 12); // foothill stone (rock!)
    snap.cgram[61] = packBgr555(18, 16, 14); // high slate (rock!)
    snap.cgram[62] = packBgr555(12, 11, 10); // dark cliff (rock!)

    snap.cgram[40] = packBgr555(26, 22, 8);  // Figaro desert gold (ground -> SEM_DESERT)
    snap.cgram[41] = packBgr555(29, 25, 10); // bright dune (ground)

    snap.cgram[50] = packBgr555(28, 29, 30); // snow peak (rock -> SEM_SNOW)
    snap.cgram[51] = packBgr555(25, 26, 28); // glacier ridge (rock)

    // OBJ sprite palette 0 (base 128)
    snap.cgram[128 + 1] = packBgr555(30, 30, 31); // white sail
    snap.cgram[128 + 2] = packBgr555(30, 24, 6);  // gold trim
    snap.cgram[128 + 3] = packBgr555(17, 10, 5);  // wood hull
    snap.cgram[128 + 4] = packBgr555(28, 6, 5);   // crimson keel

    // Build 8 Mode 7 char patterns (chars 0..7)
    std::array<uint8_t, 64> pSea{}, pShal{}, pGrass{}, pForest{}, pFoot{}, pMtn{}, pDesert{}, pSnow{};
    for (uint32_t y = 0; y < 8u; ++y) {
        for (uint32_t x = 0; x < 8u; ++x) {
            const uint32_t i = y * 8u + x;
            pSea[i]    = ((x + y) % 5u == 0u) ? 1u : 0u;
            pShal[i]   = ((x * 3u + y) % 7u == 0u) ? 3u : 2u;
            pGrass[i]  = ((x + y * 2u) % 6u == 0u) ? 11u : (((x * 3u + y) % 5u == 0u) ? 12u : 10u);
            pForest[i] = (((x & 3u) == 1u || (x & 3u) == 2u) && ((y & 3u) == 1u || (y & 3u) == 2u)) ? 21u : (((x + y) % 3u == 0u) ? 22u : 20u);
            pFoot[i]   = ((x + y) % 3u == 0u) ? 62u : 60u;
            pMtn[i]    = (y < 3u && x > 1u && x < 6u) ? 61u : (((x + y) % 4u == 0u) ? 62u : 60u);
            pDesert[i] = ((y == 2u || y == 6u) || (x + y) % 7u == 0u) ? 41u : 40u;
            pSnow[i]   = ((x + y) % 4u == 0u) ? 51u : 50u;
        }
    }
    writeMode7Char(snap, 0u, pSea);
    writeMode7Char(snap, 1u, pShal);
    writeMode7Char(snap, 2u, pGrass);
    writeMode7Char(snap, 3u, pForest);
    writeMode7Char(snap, 4u, pFoot);
    writeMode7Char(snap, 5u, pMtn);
    writeMode7Char(snap, 6u, pDesert);
    writeMode7Char(snap, 7u, pSnow);

    // Register tiles 0..7 in WRAM 0x6F50
    for (uint32_t t = 0; t < 8u; ++t) {
        writeMode7Tile(snap, t, static_cast<uint8_t>(t), static_cast<uint8_t>(t),
                       static_cast<uint8_t>(t), static_cast<uint8_t>(t));
    }

    // Paint scenic 256x256 world map (WRAM 0x10000..0x1FFFF) centered at (128, 128)
    for (uint32_t ty = 0; ty < 256u; ++ty) {
        for (uint32_t tx = 0; tx < 256u; ++tx) {
            uint8_t tile = 0u; // deep ocean default
            if (tx >= 116u && tx <= 140u && ty >= 110u && ty <= 134u) {
                if (ty >= 132u) {
                    tile = 1u; // coastal shallows
                } else if (ty >= 126u && tx >= 131u) {
                    tile = 6u; // Figaro desert peninsula
                } else if (ty >= 125u) {
                    tile = 2u; // lush southern plains
                } else if (ty >= 120u && tx <= 126u) {
                    tile = 3u; // western emerald forest
                } else if (ty >= 114u && ty <= 122u && tx >= 124u && tx <= 136u) {
                    if (ty >= 116u && ty <= 119u && tx >= 127u && tx <= 133u) {
                        tile = (ty == 117u && tx >= 129u && tx <= 131u) ? 7u : 5u; // snowy Narshe peaks
                    } else {
                        tile = 4u; // mountain foothills
                    }
                } else if (ty <= 112u || tx == 116u || tx == 140u) {
                    tile = 1u; // coastal rim
                } else {
                    tile = 2u; // inland grass
                }
            } else if (tx >= 114u && tx <= 142u && ty >= 108u && ty <= 136u) {
                tile = 1u; // shallow shelf around continent
            }
            writeWramByte(snap, 0x10000u + ty * 256u + tx, tile);
        }
    }

    writeAirshipSprite16x16(snap, objBase, 0u);
}

struct SuiteState {
    gfx_wgpu::Context ctx;
    emu::Emulator emu;
    std::unique_ptr<emu::FrameSnapshot> snap;
    std::vector<int16_t> audioBuf;
    ff6::FieldMapState fieldState;
    ff6::WorldMapState worldState;
    ff6::WorldLutData lutData;
    render::SnesGpuState snesGpu;
    render::WorldRenderer worldRenderer;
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
        std::printf("ALL_PHASE5C_TESTS_PASSED (%u/%u)\n", gSuite.passed, kTotalTests);
    } else {
        std::printf("PHASE5C_SUITE_DONE passed=%u failed=%u wgpuErrors=%u\n",
                    gSuite.passed, gSuite.failed, errs);
    }
    std::fflush(stdout);
}

void runTest26_GpuHeightfield();
void runTest27_ComputeLodAndSkyRender();
void runTest28_CameraModesAndBlobShadow();
void runTest29_WorldSurfacePresent();

// -----------------------------------------------------------------------------
// Test 25: world_state_and_lut_classification
// -----------------------------------------------------------------------------
void runTest25_WorldStateAndLut(const uint8_t* romData, int romSize) {
    gSuite.emu.init();
    if (!gSuite.emu.loadRom(romData, static_cast<size_t>(romSize))) {
        reportFail("world_state_and_lut_classification", "LakeSnes rejected ROM");
        finishSuite();
        return;
    }

    gSuite.snap = std::make_unique<emu::FrameSnapshot>();
    gSuite.emu.runFrame(*gSuite.snap, gSuite.audioBuf);
    populateSyntheticWorld(*gSuite.snap);

    gSuite.fieldState = ff6::extractFieldMapState(*gSuite.snap);
    gSuite.worldState = ff6::extractWorldMapState(*gSuite.snap, gSuite.fieldState);
    ff6::buildWorldLut(*gSuite.snap, gSuite.lutData);

    std::printf("  [lut] mode=%d worldId=%u veh=%d alt=%.1f water=%u ground=%u rock=%u canopy=%u\n",
                static_cast<int>(gSuite.fieldState.mode), gSuite.worldState.worldId,
                static_cast<int>(gSuite.worldState.vehicle), gSuite.worldState.altitude,
                gSuite.lutData.waterTiles, gSuite.lutData.groundTiles,
                gSuite.lutData.rockTiles, gSuite.lutData.canopyTiles);

    const bool ok = (gSuite.fieldState.mode == ff6::SceneMode::World &&
                     gSuite.worldState.isWorldMode &&
                     gSuite.worldState.worldId == 0u &&
                     gSuite.lutData.waterTiles > 0u &&
                     gSuite.lutData.groundTiles > 0u &&
                     gSuite.lutData.rockTiles > 0u &&
                     gSuite.lutData.canopyTiles > 0u);
    if (ok) {
        reportPass("world_state_and_lut_classification");
    } else {
        reportFail("world_state_and_lut_classification", "missing expected mode or classified tile categories");
    }

    runTest26_GpuHeightfield();
}

// -----------------------------------------------------------------------------
// Test 26: world_gpu_heightfield_3pass_compute
// -----------------------------------------------------------------------------
void runTest26_GpuHeightfield() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.snesGpu.init(dev);
    gSuite.snesGpu.upload(q, *gSuite.snap);

    const std::string hfClass = readTextFile("/wgsl/world_hf_classify.comp.wgsl");
    const std::string hfBlur  = readTextFile("/wgsl/world_hf_blur.comp.wgsl");
    const std::string hfComb  = readTextFile("/wgsl/world_hf_combine.comp.wgsl");
    const std::string fsVert  = readTextFile("/wgsl/common_fullscreen.vert.wgsl");
    const std::string skyFrag = readTextFile("/wgsl/world_sky.frag.wgsl");
    const std::string dptFrag = readTextFile("/wgsl/world_depth.frag.wgsl");
    const std::string terFrag = readTextFile("/wgsl/world_terrain.frag.wgsl");
    const std::string blbVert = readTextFile("/wgsl/world_blob.vert.wgsl");
    const std::string blbFrag = readTextFile("/wgsl/world_blob.frag.wgsl");

    render::WorldShaderSources srcs{};
    srcs.hfClassifyComp = hfClass.c_str();
    srcs.hfBlurComp     = hfBlur.c_str();
    srcs.hfCombineComp  = hfComb.c_str();
    srcs.fullscreenVert = fsVert.c_str();
    srcs.skyFrag        = skyFrag.c_str();
    srcs.depthFrag      = dptFrag.c_str();
    srcs.terrainFrag    = terFrag.c_str();
    srcs.blobVert       = blbVert.c_str();
    srcs.blobFrag       = blbFrag.c_str();

    if (!gSuite.worldRenderer.init(dev, srcs, kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        reportFail("world_gpu_heightfield_3pass_compute", "WorldRenderer::init failed");
        finishSuite();
        return;
    }

    auto enc = gSuite.ctx.createEncoder("test26_hf");
    gSuite.worldRenderer.rebuildHeightfield(dev, q, enc, gSuite.snesGpu, gSuite.lutData);

    const auto& hf = gSuite.worldRenderer.heightfieldTexture();
    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, hf, 0, 0,
        [](bool ok, const std::vector<uint8_t>& d) {
            if (!ok || d.size() < 256u * 256u * 8u) {
                reportFail("world_gpu_heightfield_3pass_compute", "heightfield readback failed");
                runTest27_ComputeLodAndSkyRender();
                return;
            }
            auto sampleRG = [&](uint32_t tx, uint32_t ty, float& r, float& g) {
                const size_t idx = (static_cast<size_t>(ty) * 256u + tx) * 8u;
                uint16_t hr = 0, hg = 0;
                std::memcpy(&hr, d.data() + idx + 0u, 2);
                std::memcpy(&hg, d.data() + idx + 2u, 2);
                r = halfToFloat(hr);
                g = halfToFloat(hg);
            };
            float oceanR, oceanG, plainsR, plainsG, peakR, peakG, forestR, forestG;
            sampleRG(10u, 10u, oceanR, oceanG);
            sampleRG(128u, 128u, plainsR, plainsG);
            sampleRG(130u, 117u, peakR, peakG);
            sampleRG(123u, 123u, forestR, forestG);

            std::printf("  [hf] ocean=%.2f plains=%.2f peak=%.2f forest=(r=%.2f,g=%.2f)\n",
                        oceanR, plainsR, peakR, forestR, forestG);
            if (oceanR < -1.0f && plainsR > 0.5f && peakR > 18.0f && forestG > 1.0f) {
                reportPass("world_gpu_heightfield_3pass_compute");
            } else {
                reportFail("world_gpu_heightfield_3pass_compute", "heightfield elevations outside expected range");
            }
            runTest27_ComputeLodAndSkyRender();
        });
}

// -----------------------------------------------------------------------------
// Test 27: world_compute_lod_terrain_and_sky_render
// -----------------------------------------------------------------------------
struct Test27State {
    bool argsDone = false;
    bool imgDone = false;
    uint32_t visiblePatches = 0;
    uint32_t tiersUsed = 0;
    uint32_t nonZeroFirstInst = 0;
    uint32_t lit = 0;
    uint32_t skyLit = 0;
    size_t distinctColors = 0;
};

void runTest27_ComputeLodAndSkyRender() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    render::WorldRenderParams wp{};
    wp.camera = render::WorldRenderer::buildWorldCamera(
        2048.0f, 8.0f, 2036.0f, 0.20f, ff6::WorldVehicle::Airship, 48.0f, kOutW, kOutH);
    wp.time = 1.25f;
    wp.ruinWorld = false;
    wp.objTileBase1 = gSuite.fieldState.objTileBase1;
    wp.patchSize = 96.0f;
    wp.patchCount = 16u;
    wp.blobs.push_back({2048.0f, 2048.0f, 18.0f, 14.0f, 0.60f, 3.0f, 1.0f, 0.20f});
    wp.sprites.push_back({2048.0f, 2048.0f, 22.0f, 28.0f, 0u, 0u, false, false, true});

    auto rt = std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH, .format = gfx_wgpu::GlFormat::RGBA8,
                                   .renderAttachment = true, .sampled = false, .copySrc = true, .copyDst = false,
                                   .label = "world_test27_rt"}));

    auto st = std::make_shared<Test27State>();
    auto maybeFinish = [st, rt]() {
        if (!st->argsDone || !st->imgDone) return;
        std::printf("  [world] visible=%u tiers=%u nonZeroFirstInst=%u lit=%u/%u skyLit=%u distinct=%zu\n",
                    st->visiblePatches, st->tiersUsed, st->nonZeroFirstInst,
                    st->lit, kOutW * kOutH, st->skyLit, st->distinctColors);
        const bool ok = (st->visiblePatches > 20u && st->tiersUsed >= 2u && st->nonZeroFirstInst == 0u &&
                         st->lit > 180000u && st->skyLit > 1000u && st->distinctColors > 128u);
        if (ok) {
            reportPass("world_compute_lod_terrain_and_sky_render");
        } else {
            reportFail("world_compute_lod_terrain_and_sky_render", "LOD stats or rendered frame failed checks");
        }
        runTest28_CameraModesAndBlobShadow();
    };

    auto enc = gSuite.ctx.createEncoder("test27_world");
    gSuite.worldRenderer.render(
        dev, q, enc, gSuite.snesGpu, wp, rt->defaultView(), wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);

    // Readback indirect draw args + rendered image (use separate encoder for args after submit)
    auto argsEnc = gSuite.ctx.createEncoder("test27_args");
    const auto& argsBuf = gSuite.worldRenderer.terrainLod().drawArgsBuffer();
    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, *rt, 0, 0,
        [st, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
            st->imgDone = true;
            if (ok && d.size() >= kOutW * kOutH * 4u) {
                std::set<uint32_t> colors;
                for (uint32_t y = 0; y < kOutH; ++y) {
                    for (uint32_t x = 0; x < kOutW; ++x) {
                        const size_t i = (static_cast<size_t>(y) * kOutW + x) * 4u;
                        const uint8_t r = d[i + 0u];
                        const uint8_t g = d[i + 1u];
                        const uint8_t b = d[i + 2u];
                        if (r > 10u || g > 10u || b > 10u) {
                            ++st->lit;
                            if (y < 64u) ++st->skyLit;
                        }
                        if (colors.size() < 512u) {
                            colors.insert((static_cast<uint32_t>(r >> 2) << 12) |
                                          (static_cast<uint32_t>(g >> 2) << 6) |
                                          static_cast<uint32_t>(b >> 2));
                        }
                    }
                }
                st->distinctColors = colors.size();
#ifdef __EMSCRIPTEN__
                js_store_phase5c_pixels(d.data(), static_cast<int>(kOutW * kOutH * 4u),
                                        static_cast<int>(kOutW), static_cast<int>(kOutH));
#endif
            }
            maybeFinish();
        });

    gfx_wgpu::ReadbackPool::readBuffer(
        dev, q, argsEnc, argsBuf, 0,
        gfx_wgpu::TerrainLodPipeline::kTierCount * sizeof(gfx_wgpu::TerrainDrawIndirectArgs),
        [st, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
            st->argsDone = true;
            if (ok && d.size() >= gfx_wgpu::TerrainLodPipeline::kTierCount * sizeof(gfx_wgpu::TerrainDrawIndirectArgs)) {
                const auto* args = reinterpret_cast<const gfx_wgpu::TerrainDrawIndirectArgs*>(d.data());
                for (uint32_t t = 0; t < gfx_wgpu::TerrainLodPipeline::kTierCount; ++t) {
                    st->visiblePatches += args[t].instanceCount;
                    if (args[t].instanceCount > 0u) ++st->tiersUsed;
                    if (args[t].firstInstance != 0u) ++st->nonZeroFirstInst;
                }
            }
            maybeFinish();
        });
}

// -----------------------------------------------------------------------------
// Test 28: world_camera_modes_and_blob_shadow
// -----------------------------------------------------------------------------
struct Test28State {
    uint32_t doneCount = 0;
    std::vector<uint8_t> footPx;
    std::vector<uint8_t> chocPx;
    std::vector<uint8_t> airPx;
    std::vector<uint8_t> ruinPx;
    uint32_t blobLumOff = 0;
    uint32_t blobLumOn = 0;
};

void runTest28_CameraModesAndBlobShadow() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    auto st = std::make_shared<Test28State>();

    auto makeRt = [&](const char* label) {
        return std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
            dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH, .format = gfx_wgpu::GlFormat::RGBA8,
                                       .renderAttachment = true, .sampled = false, .copySrc = true, .copyDst = false,
                                       .label = label}));
    };
    auto rtFoot = makeRt("w28_foot");
    auto rtChoc = makeRt("w28_choc");
    auto rtAir  = makeRt("w28_air");
    auto rtRuin = makeRt("w28_ruin");
    auto rtOff  = makeRt("w28_blob_off");
    auto rtOn   = makeRt("w28_blob_on");

    auto checkDone = [st, rtFoot, rtChoc, rtAir, rtRuin, rtOff, rtOn]() {
        if (++st->doneCount < 6u) return;
        auto countDiff = [](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) -> uint32_t {
            if (a.size() != b.size()) return 0u;
            uint32_t diff = 0u;
            for (size_t i = 0; i < a.size(); i += 4u) {
                const int d = std::abs(int(a[i]) - int(b[i])) +
                              std::abs(int(a[i + 1u]) - int(b[i + 1u])) +
                              std::abs(int(a[i + 2u]) - int(b[i + 2u]));
                if (d > 12) ++diff;
            }
            return diff;
        };
        const uint32_t dFootAir = countDiff(st->footPx, st->airPx);
        const uint32_t dChocAir = countDiff(st->chocPx, st->airPx);
        const uint32_t dBalRuin = countDiff(st->airPx, st->ruinPx);
        const int blobDelta = static_cast<int>(st->blobLumOff) - static_cast<int>(st->blobLumOn);
        std::printf("  [cam/blob] diffFootAir=%u diffChocAir=%u diffBalRuin=%u blobOff=%u blobOn=%u delta=%d\n",
                    dFootAir, dChocAir, dBalRuin, st->blobLumOff, st->blobLumOn, blobDelta);
        if (dFootAir > 40000u && dChocAir > 40000u && dBalRuin > 40000u && blobDelta > 10) {
            reportPass("world_camera_modes_and_blob_shadow");
        } else {
            reportFail("world_camera_modes_and_blob_shadow", "camera mode diffs or blob shadow darkening too small");
        }
        runTest29_WorldSurfacePresent();
    };

    auto renderCase = [&](const char* label, ff6::WorldVehicle veh, float alt, bool ruin,
                          bool withBlob, const std::shared_ptr<gfx_wgpu::Texture>& rt,
                          std::vector<uint8_t>* outPx, uint32_t* outCenterLum) {
        render::WorldRenderParams wp{};
        wp.camera = render::WorldRenderer::buildWorldCamera(2048.0f, 6.0f, 2048.0f, 0.0f, veh, alt, kOutW, kOutH);
        wp.time = 0.5f;
        wp.ruinWorld = ruin;
        wp.objTileBase1 = gSuite.fieldState.objTileBase1;
        if (withBlob) {
            wp.blobs.push_back({2048.0f, 2048.0f, 36.0f, 36.0f, 0.85f, 4.0f, 0.0f, 0.0f});
        }
        auto enc = gSuite.ctx.createEncoder(label);
        gSuite.worldRenderer.render(dev, q, enc, gSuite.snesGpu, wp, rt->defaultView(),
                                    wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH);
        gfx_wgpu::ReadbackPool::readTexture2D(
            dev, q, enc, *rt, 0, 0,
            [outPx, outCenterLum, checkDone](bool ok, const std::vector<uint8_t>& d) {
                if (ok && d.size() >= kOutW * kOutH * 4u) {
                    if (outPx) *outPx = d;
                    if (outCenterLum) {
                        const size_t ci = ((kOutH / 2u) * kOutW + (kOutW / 2u)) * 4u;
                        *outCenterLum = d[ci] + d[ci + 1u] + d[ci + 2u];
                    }
                }
                checkDone();
            });
    };

    renderCase("w28_foot",     ff6::WorldVehicle::Foot,    0.0f,  false, false, rtFoot, &st->footPx, nullptr);
    renderCase("w28_choc",     ff6::WorldVehicle::Chocobo, 0.0f,  false, false, rtChoc, &st->chocPx, nullptr);
    renderCase("w28_air",      ff6::WorldVehicle::Airship, 56.0f, false, false, rtAir,  &st->airPx,  nullptr);
    renderCase("w28_ruin",     ff6::WorldVehicle::Airship, 56.0f, true,  false, rtRuin, &st->ruinPx, nullptr);
    renderCase("w28_blob_off", ff6::WorldVehicle::Foot,    0.0f,  false, false, rtOff,  nullptr,     &st->blobLumOff);
    renderCase("w28_blob_on",  ff6::WorldVehicle::Foot,    0.0f,  false, true,  rtOn,   nullptr,     &st->blobLumOn);
}

// -----------------------------------------------------------------------------
// Test 29: world_hd2d_surface_present
// -----------------------------------------------------------------------------
int gSurfacePresented = 0;

bool presentTick(double /*t*/, void* /*u*/) {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    wgpu::TextureView view = gSuite.ctx.acquireSurfaceView();
    if (!view) {
        reportFail("world_hd2d_surface_present", "acquireSurfaceView returned null");
        finishSuite();
        return false;
    }
    render::WorldRenderParams wp{};
    wp.camera = render::WorldRenderer::buildWorldCamera(
        2048.0f, 8.0f, 2000.0f, 0.12f * static_cast<float>(gSurfacePresented),
        ff6::WorldVehicle::Airship, 48.0f, kOutW, kOutH);
    wp.time = static_cast<float>(gSurfacePresented) * 0.2f;
    wp.objTileBase1 = gSuite.fieldState.objTileBase1;
    wp.blobs.push_back({2048.0f, 2032.0f, 18.0f, 14.0f, 0.55f, 3.0f, 1.0f, 0.0f});
    wp.sprites.push_back({2048.0f, 2032.0f, 22.0f, 28.0f, 0u, 0u, false, false, true});

    auto enc = gSuite.ctx.createEncoder("test29_surface");
    gSuite.worldRenderer.render(
        dev, q, enc, gSuite.snesGpu, wp, view, gSuite.surfaceFormat, kOutW, kOutH);
    gSuite.ctx.submit(enc);

    if (++gSurfacePresented < 5) return true;
    std::printf("  [surface] presented=%d fmt=%u\n", gSurfacePresented, static_cast<unsigned>(gSuite.surfaceFormat));
    if (gSuite.ctx.uncapturedErrorCount() == 0) {
        reportPass("world_hd2d_surface_present");
    } else {
        reportFail("world_hd2d_surface_present", "uncaptured WebGPU errors occurred");
    }
    finishSuite();
    return false;
}

void runTest29_WorldSurfacePresent() {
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
EMSCRIPTEN_KEEPALIVE void ff6_test5c_start(const uint8_t* romData, int romSize) {
    runTest25_WorldStateAndLut(romData, romSize);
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

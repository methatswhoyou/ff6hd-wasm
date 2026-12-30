#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../emu/snes_emulator.hpp"
#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "../render/flat2d_renderer.hpp"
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
            Module.ccall('ff6_test_start', null, ['number', 'number'], [ptr, bytes.length]);
            Module._free(ptr);
        })
        .catch(err => {
            console.error('[test5a] Failed fetching test ROM:', err);
            Module.print('TEST_FAIL rom_fetch: ' + err);
        });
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

float halfToFloat(uint16_t h) {
    uint32_t s = (h >> 15) & 1u;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s << 31;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3ffu;
            out = (s << 31) | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = (s << 31) | 0x7f800000u | (m << 13);
    } else {
        out = (s << 31) | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

uint64_t hashBytes(const uint8_t* data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

struct SuiteState {
    gfx_wgpu::Context ctx;
    wgpu::TextureFormat surfaceFormat = wgpu::TextureFormat::BGRA8Unorm;
    emu::Emulator emu;
    emu::FrameSnapshot brightSnap;
    std::vector<int16_t> audioBuf;
    render::SnesGpuState snesGpu;
    render::Flat2DRenderer flat2d;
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
        std::printf("ALL_PHASE5A_TESTS_PASSED (5/5)\n");
    } else {
        std::printf("PHASE5A_SUITE_DONE passed=%d failed=%d\n", gSuite.passed, gSuite.failed);
    }
    std::fflush(stdout);
}

void runTest16_SnesGpuAndFlat2D();
void runTest17_AaNativeLiveVramDecode();
void runTest18_InputSavestateAndSram();
void runTest19_WebGpuCanvasSurfacePresent();

// -----------------------------------------------------------------------------
// Test 15: lakesnes_load_ff6_rom_and_boot
// -----------------------------------------------------------------------------
void runTest15_LoadAndBoot(const uint8_t* romData, int romSize) {
    if (!gSuite.emu.init() || !gSuite.emu.loadRom(romData, static_cast<size_t>(romSize))) {
        reportFail("lakesnes_load_ff6_rom_and_boot", "failed to load ROM");
        finishSuite();
        return;
    }

    const std::string title = gSuite.emu.romTitle();
    if (title.find("FINAL FANTASY 3") == std::string::npos) {
        reportFail("lakesnes_load_ff6_rom_and_boot", "unexpected title: " + title);
        finishSuite();
        return;
    }

    uint32_t nonZeroAudio = 0;
    uint32_t bestLit = 0;
    uint32_t bestDistinct = 0;
    uint32_t capturedFrame = 0;
    auto curSnap = std::make_unique<emu::FrameSnapshot>();

    for (uint32_t f = 0; f < 900u; ++f) {
        gSuite.emu.runFrame(*curSnap, gSuite.audioBuf);

        for (int16_t s : gSuite.audioBuf) {
            if (s != 0) ++nonZeroAudio;
        }

        if (f >= 360u) {
            uint32_t lit = 0;
            std::set<uint32_t> colors;
            for (size_t i = 0; i < 256u * 224u; ++i) {
                const uint8_t r = curSnap->compositeRgba[i * 4u + 0u];
                const uint8_t g = curSnap->compositeRgba[i * 4u + 1u];
                const uint8_t b = curSnap->compositeRgba[i * 4u + 2u];
                if (r > 8u || g > 8u || b > 8u) ++lit;
                if (colors.size() < 64u) {
                    colors.insert((static_cast<uint32_t>(r) << 16) |
                                  (static_cast<uint32_t>(g) << 8) | b);
                }
            }

            if (lit > bestLit || (lit > 5000u && bestDistinct < colors.size())) {
                bestLit = lit;
                bestDistinct = static_cast<uint32_t>(colors.size());
                gSuite.brightSnap = *curSnap;
                capturedFrame = f;
            }
            // Wait until both a bright multi-color intro frame and live SPC700 audio have been observed.
            if (bestLit > 5000u && bestDistinct >= 12u && nonZeroAudio > 0u && f >= 760u) {
                break;
            }
        }
    }

    std::printf("  [boot] title='%s' frame=%u scanlines=%u lit=%u distinct=%u nonZeroAudio=%u mode=%u bri=%u\n",
                title.c_str(), capturedFrame, gSuite.brightSnap.scanlinesCaptured,
                bestLit, bestDistinct, nonZeroAudio,
                gSuite.brightSnap.ppuModeMid, gSuite.brightSnap.brightnessMid);

    if (bestLit > 5000u && bestDistinct > 10u && gSuite.brightSnap.scanlinesCaptured >= 224u && nonZeroAudio > 0u) {
        reportPass("lakesnes_load_ff6_rom_and_boot");
    } else {
        reportFail("lakesnes_load_ff6_rom_and_boot", "frame or audio threshold not met");
    }

    runTest16_SnesGpuAndFlat2D();
}

// -----------------------------------------------------------------------------
// Test 16: snes_gpu_state_and_flat2d_wgsl
// -----------------------------------------------------------------------------
void runTest16_SnesGpuAndFlat2D() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.snesGpu.init(dev);
    const std::string vs = readTextFile("/wgsl/common_fullscreen.vert.wgsl");
    const std::string fs = readTextFile("/wgsl/flat2d.frag.wgsl");
    const std::string cs = readTextFile("/wgsl/aa_native.comp.wgsl");

    if (!gSuite.flat2d.init(dev, vs.c_str(), fs.c_str(), cs.c_str(), wgpu::TextureFormat::RGBA8Unorm)) {
        reportFail("snes_gpu_state_and_flat2d_wgsl", "Flat2DRenderer::init failed");
        runTest17_AaNativeLiveVramDecode();
        return;
    }

    gSuite.snesGpu.upload(q, gSuite.brightSnap);

    auto rt = std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{
                 .width = kOutW,
                 .height = kOutH,
                 .format = gfx_wgpu::GlFormat::RGBA8,
                 .renderAttachment = true,
                 .sampled = false,
                 .copySrc = true,
                 .copyDst = false,
                 .label = "flat2d_test_rt",
             }));

    auto enc = gSuite.ctx.createEncoder("test16_flat2d");
    gSuite.flat2d.renderToTarget(
        dev, q, enc, gSuite.snesGpu, rt->defaultView(), wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH, 2.0f);

    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, *rt, 0, 0,
        [rt](bool ok, const std::vector<uint8_t>& d) {
            if (!ok || d.size() < kOutW * kOutH * 4u) {
                reportFail("snes_gpu_state_and_flat2d_wgsl", "readback failed");
                runTest17_AaNativeLiveVramDecode();
                return;
            }
            uint64_t errNormal = 0;
            uint64_t errFlipped = 0;
            uint32_t closeMatch = 0;
            uint32_t total = 0;
            for (uint32_t y = 0; y < 224u; ++y) {
                for (uint32_t x = 0; x < 256u; ++x) {
                    const size_t gi = (static_cast<size_t>(y * 2u) * kOutW + (x * 2u)) * 4u;
                    const size_t si = (static_cast<size_t>(y) * 256u + x) * 4u;
                    const size_t sfi = (static_cast<size_t>(223u - y) * 256u + x) * 4u;

                    int dNorm = 0;
                    int dFlip = 0;
                    for (int c = 0; c < 3; ++c) {
                        dNorm += std::abs(static_cast<int>(d[gi + c]) - static_cast<int>(gSuite.brightSnap.compositeRgba[si + c]));
                        dFlip += std::abs(static_cast<int>(d[gi + c]) - static_cast<int>(gSuite.brightSnap.compositeRgba[sfi + c]));
                    }
                    errNormal += static_cast<uint64_t>(dNorm);
                    errFlipped += static_cast<uint64_t>(dFlip);
                    if (dNorm <= 18) ++closeMatch;
                    ++total;
                }
            }
            const double avgErr = static_cast<double>(errNormal) / static_cast<double>(total * 3u);
            const double matchPct = 100.0 * static_cast<double>(closeMatch) / static_cast<double>(total);
            std::printf("  [flat2d] avgErr=%.2f flipErr=%llu normErr=%llu matchPct=%.1f%%\n",
                        avgErr, static_cast<unsigned long long>(errFlipped),
                        static_cast<unsigned long long>(errNormal), matchPct);

            if (avgErr < 10.0 && matchPct > 90.0 && errNormal <= errFlipped) {
                reportPass("snes_gpu_state_and_flat2d_wgsl");
            } else {
                reportFail("snes_gpu_state_and_flat2d_wgsl", "pixel correlation or Y-orientation failed");
            }
            runTest17_AaNativeLiveVramDecode();
        });
}

// -----------------------------------------------------------------------------
// Test 17: aa_native_comp_live_vram_decode
// -----------------------------------------------------------------------------
void runTest17_AaNativeLiveVramDecode() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    // Verify aa/native.comp against real FF6 VRAM + CGRAM!
    // Find a non-zero 4bpp tile in live VRAM and a non-zero CGRAM palette entry,
    // and ensure WRAM 0x1C000 points at it if live intro WRAM hasn't initialized field tables yet.
    auto testSnap = std::make_unique<emu::FrameSnapshot>(gSuite.brightSnap);
    uint32_t nonZeroTile = 0;
    for (uint32_t t = 1u; t < 256u; ++t) {
        bool any = false;
        for (uint32_t w = 0; w < 16u; ++w) {
            if (testSnap->snesMemory[t * 16u + w] != 0u) {
                any = true;
                break;
            }
        }
        if (any) {
            nonZeroTile = t;
            break;
        }
    }
    uint32_t nonZeroPal = 0;
    for (uint32_t p = 0; p < 8u; ++p) {
        for (uint32_t c = 1u; c < 16u; ++c) {
            if (testSnap->cgram[p * 16u + c] != 0u) {
                nonZeroPal = p;
                break;
            }
        }
        if (nonZeroPal != 0u) break;
    }

    // Write tile entry at WRAM 0x1C000 (row 128 + 0x1C000/512) pointing to the live VRAM tile + live CGRAM palette
    const uint16_t entry = static_cast<uint16_t>((nonZeroTile & 0x3FFu) | ((nonZeroPal & 7u) << 10));
    const size_t wramBase = 0x8000u;  // start of WRAM in uint16 words
    for (size_t qIdx = 0; qIdx < 4u; ++qIdx) {
        testSnap->snesMemory[wramBase + (0x1C000u + qIdx * 512u) / 2u] = entry;
    }
    gSuite.snesGpu.upload(q, *testSnap);

    auto enc = gSuite.ctx.createEncoder("test17_aa_native");
    gSuite.flat2d.dispatchAaNative(dev, q, enc, gSuite.snesGpu, 0u, 0u, 0u, 64u);

    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, gSuite.flat2d.aaOutTexture(), 0, 0,
        [nonZeroTile, nonZeroPal](bool ok, const std::vector<uint8_t>& d) {
            if (!ok || d.size() < 16u * 16u * 8u) {
                reportFail("aa_native_comp_live_vram_decode", "readback failed");
                runTest18_InputSavestateAndSram();
                return;
            }
            uint32_t litPx = 0;
            uint32_t alphaPx = 0;
            for (size_t i = 0; i < 16u * 16u; ++i) {
                uint16_t hr, hg, hb, ha;
                std::memcpy(&hr, d.data() + i * 8u + 0u, 2);
                std::memcpy(&hg, d.data() + i * 8u + 2u, 2);
                std::memcpy(&hb, d.data() + i * 8u + 4u, 2);
                std::memcpy(&ha, d.data() + i * 8u + 6u, 2);
                const float r = halfToFloat(hr);
                const float g = halfToFloat(hg);
                const float b = halfToFloat(hb);
                const float a = halfToFloat(ha);
                if (a > 0.5f) ++alphaPx;
                if (r > 0.001f || g > 0.001f || b > 0.001f) ++litPx;
            }
            std::printf("  [aa_native] tile=%u pal=%u alphaPx=%u litPx=%u\n",
                        nonZeroTile, nonZeroPal, alphaPx, litPx);
            if (nonZeroTile > 0u && alphaPx > 0u && litPx > 0u) {
                reportPass("aa_native_comp_live_vram_decode");
            } else {
                reportFail("aa_native_comp_live_vram_decode", "decoded slice had no lit pixels");
            }
            runTest18_InputSavestateAndSram();
        });
}

// -----------------------------------------------------------------------------
// Test 18: snes_input_savestate_and_sram_roundtrip
// -----------------------------------------------------------------------------
void runTest18_InputSavestateAndSram() {
    auto state = gSuite.emu.saveState();
    auto refSnap = std::make_unique<emu::FrameSnapshot>();
    gSuite.emu.runFrame(*refSnap, gSuite.audioBuf);
    const uint64_t refHash = hashBytes(refSnap->compositeRgba.data(), refSnap->compositeRgba.size());

    // Advance 15 frames with Start toggled
    for (int i = 0; i < 15; ++i) {
        gSuite.emu.setButton(emu::Button::Start, (i < 5));
        gSuite.emu.runFrame(*refSnap, gSuite.audioBuf);
    }

    const bool loadOk = gSuite.emu.loadState(state.data(), state.size());
    gSuite.emu.setButton(emu::Button::Start, false);
    gSuite.emu.runFrame(*refSnap, gSuite.audioBuf);
    const uint64_t replayHash = hashBytes(refSnap->compositeRgba.data(), refSnap->compositeRgba.size());

    auto bat = gSuite.emu.saveBattery();
    bool batOk = false;
    if (!bat.empty()) {
        bat[0] ^= 0x5Au;
        batOk = gSuite.emu.loadBattery(bat.data(), bat.size());
        auto bat2 = gSuite.emu.saveBattery();
        batOk = batOk && (bat2 == bat);
    }

    std::printf("  [state] stateSize=%zu hashMatch=%d batSize=%zu batOk=%d\n",
                state.size(), (refHash == replayHash) ? 1 : 0, bat.size(), batOk ? 1 : 0);

    if (state.size() > 50000u && loadOk && refHash == replayHash && batOk) {
        reportPass("snes_input_savestate_and_sram_roundtrip");
    } else {
        reportFail("snes_input_savestate_and_sram_roundtrip", "save state or SRAM roundtrip mismatch");
    }

    runTest19_WebGpuCanvasSurfacePresent();
}

// -----------------------------------------------------------------------------
// Test 19: webgpu_canvas_surface_present
// -----------------------------------------------------------------------------
int gSurfacePresented = 0;

bool presentTick(double /*time*/, void* /*user*/) {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.snesGpu.upload(q, gSuite.brightSnap);
    wgpu::TextureView view = gSuite.ctx.acquireSurfaceView();
    if (!view) {
        std::printf("  [surface] presented=%d fmt=%u\n", gSurfacePresented, static_cast<unsigned>(gSuite.surfaceFormat));
        reportFail("webgpu_canvas_surface_present", "acquireSurfaceView returned null");
        finishSuite();
        return false;
    }
    auto enc = gSuite.ctx.createEncoder("test19_surface");
    gSuite.flat2d.renderToTarget(
        dev, q, enc, gSuite.snesGpu, view, gSuite.surfaceFormat, kOutW, kOutH, 2.0f);
    gSuite.ctx.submit(enc);
    ++gSurfacePresented;

    if (gSurfacePresented < 5) {
        return true;  // keep requesting next animation frame
    }
    std::printf("  [surface] presented=%d fmt=%u\n", gSurfacePresented, static_cast<unsigned>(gSuite.surfaceFormat));
    reportPass("webgpu_canvas_surface_present");
    finishSuite();
    return false;
}

void runTest19_WebGpuCanvasSurfacePresent() {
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
EMSCRIPTEN_KEEPALIVE void ff6_test_start(const uint8_t* romData, int romSize) {
    runTest15_LoadAndBoot(romData, romSize);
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

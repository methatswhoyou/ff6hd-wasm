#include <SDL3/SDL.h>

#include <algorithm>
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
#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "../platform/font_atlas.hpp"
#include "../platform/web_storage.hpp"
#include "../render/opening_renderer.hpp"
#include "../render/post_pipeline.hpp"
#include "../render/ui_overlay.hpp"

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
            Module.ccall('ff6_test5e_rom_ready', null, ['number', 'number'], [ptr, bytes.length]);
            Module._free(ptr);
        })
        .catch(err => {
            console.error('[test5e] Failed fetching test ROM:', err);
            Module.print('TEST_FAIL rom_fetch: ' + err);
        });
});

EM_JS(void, js_store_opening_pixels, (const void* ptr, int byteLen, int w, int h), {
    window.__ff6Phase5eOpeningPixels = {
        width: w,
        height: h,
        data: Array.from(HEAPU8.subarray(ptr, ptr + byteLen))
    };
});

EM_JS(void, js_store_ui_pixels, (const void* ptr, int byteLen, int w, int h), {
    window.__ff6Phase5eUiPixels = {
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

struct SuiteState {
    gfx_wgpu::Context ctx;
    wgpu::TextureFormat surfaceFormat = wgpu::TextureFormat::BGRA8Unorm;
    render::OpeningRenderer opening;
    render::PostPipeline post;
    render::UiOverlayRenderer uiOverlay;
    platform::FontAtlas font;
    gfx_wgpu::Texture sceneTex;
    gfx_wgpu::Texture copyTex;
    emu::Emulator emu;
    std::unique_ptr<emu::FrameSnapshot> snap;
    std::vector<int16_t> audioBuf;

    int passed = 0;
    int failed = 0;
    int surfacePresented = 0;
    float animTime = 3.8f;
};

SuiteState gSuite;

void reportPass(const char* name) {
    ++gSuite.passed;
    std::printf("TEST_PASS %s\n", name);
    std::fflush(stdout);
}

void reportFail(const char* name, const char* msg) {
    ++gSuite.failed;
    std::printf("TEST_FAIL %s: %s\n", name, msg);
    std::fflush(stdout);
}

void finishSuite() {
    if (gSuite.failed == 0 && gSuite.passed == static_cast<int>(kTotalTests)) {
        std::printf("ALL_PHASE5E_TESTS_PASSED (%d/%u)\n", gSuite.passed, kTotalTests);
    } else {
        std::printf("PHASE5E_SUITE_DONE (passed=%d failed=%d)\n", gSuite.passed, gSuite.failed);
    }
    std::fflush(stdout);
}

size_t countPixelDiff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int threshold = 4) {
    if (a.size() != b.size() || a.empty()) return 0u;
    size_t diff = 0u;
    for (size_t i = 0; i + 3u < a.size(); i += 4u) {
        const int dr = std::abs(static_cast<int>(a[i + 0]) - static_cast<int>(b[i + 0]));
        const int dg = std::abs(static_cast<int>(a[i + 1]) - static_cast<int>(b[i + 1]));
        const int db = std::abs(static_cast<int>(a[i + 2]) - static_cast<int>(b[i + 2]));
        if (dr + dg + db > threshold) ++diff;
    }
    return diff;
}

void runTest36_OpeningAndPostRender();
void runTest37_PostBloomAndLutDelta();
void runTest38_UiOverlayRender();
void runTest39_SurfacePresentAndRomBoot();

// -----------------------------------------------------------------------------
// Test 35: opening_sdf_png_decode_and_init
// -----------------------------------------------------------------------------
void runTest35_DecodeAndInit() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    std::vector<uint8_t> pngBytes;
    if (!platform::readFileBytes("/assets/opening/title-sdf.png", pngBytes)) {
        reportFail("opening_sdf_png_decode_and_init", "failed reading /assets/opening/title-sdf.png");
        return;
    }
    render::DecodedGrayPng sdf;
    if (!render::decodeGrayscalePng(pngBytes.data(), pngBytes.size(), sdf)) {
        reportFail("opening_sdf_png_decode_and_init", "decodeGrayscalePng failed");
        return;
    }

    size_t insidePx = 0u, outsidePx = 0u;
    for (uint8_t v : sdf.pixels) {
        if (v > 128u) ++insidePx;
        else ++outsidePx;
    }

    const std::string fsVert = readTextFile("/wgsl/common_fullscreen.vert.wgsl");
    const std::string oClouds = readTextFile("/wgsl/opening_storm_clouds.frag.wgsl");
    const std::string oBolts = readTextFile("/wgsl/opening_storm_bolts.frag.wgsl");
    const std::string oTitle = readTextFile("/wgsl/opening_title_logo.frag.wgsl");
    render::OpeningShaderSources os{};
    os.fullscreenVert = fsVert.c_str();
    os.stormCloudsFrag = oClouds.c_str();
    os.stormBoltsFrag = oBolts.c_str();
    os.titleLogoFrag = oTitle.c_str();
    const bool openOk = gSuite.opening.init(dev, q, os, sdf, kOutW, kOutH);

    const std::string pDown = readTextFile("/wgsl/post_bloom_down.frag.wgsl");
    const std::string pUp = readTextFile("/wgsl/post_bloom_up.frag.wgsl");
    const std::string pFinal = readTextFile("/wgsl/post_final.frag.wgsl");
    const bool postOk = gSuite.post.init(dev, pDown.c_str(), pUp.c_str(), pFinal.c_str(),
                                         kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm);

    std::vector<uint8_t> ttf;
    const bool fontOk = platform::readFileBytes("/assets/fonts/ui-japanese.ttf", ttf) &&
                        gSuite.font.buildFromMemory(ttf.data(), ttf.size(), 12u, 1024u);

    const std::string uBlur = readTextFile("/wgsl/ui_blur.frag.wgsl");
    const std::string uBack = readTextFile("/wgsl/ui_backdrop.frag.wgsl");
    const std::string uVert = readTextFile("/wgsl/ui_ui.vert.wgsl");
    const std::string uFrag = readTextFile("/wgsl/ui_ui.frag.wgsl");
    render::UiShaderSources us{};
    us.blurFrag = uBlur.c_str();
    us.backdropFrag = uBack.c_str();
    us.uiVert = uVert.c_str();
    us.uiFrag = uFrag.c_str();
    const bool uiOk = gSuite.uiOverlay.init(dev, q, us, kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm) &&
                      fontOk && gSuite.uiOverlay.uploadFontAtlas(dev, q, gSuite.font);

    gSuite.sceneTex = gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH,
                                   .format = gfx_wgpu::GlFormat::RGBA8,
                                   .renderAttachment = true, .sampled = true,
                                   .copySrc = true, .copyDst = false,
                                   .label = "t5e_scene"});
    gSuite.copyTex = gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH,
                                   .format = gfx_wgpu::GlFormat::RGBA8,
                                   .renderAttachment = true, .sampled = false,
                                   .copySrc = true, .copyDst = true,
                                   .label = "t5e_copy"});

    std::printf("  [sdf] %ux%u inside=%zu outside=%zu glyphs=%u open=%d post=%d ui=%d\n",
                sdf.width, sdf.height, insidePx, outsidePx, gSuite.font.glyphCount(),
                openOk ? 1 : 0, postOk ? 1 : 0, uiOk ? 1 : 0);

    if (sdf.width == 2048u && sdf.height == 768u && insidePx > 10000u && outsidePx > 100000u &&
        openOk && postOk && uiOk) {
        reportPass("opening_sdf_png_decode_and_init");
        runTest36_OpeningAndPostRender();
    } else {
        reportFail("opening_sdf_png_decode_and_init", "SDF decode or renderer init failed");
        finishSuite();
    }
}

// -----------------------------------------------------------------------------
// Test 36: opening_storm_bolts_title_and_post_render
// -----------------------------------------------------------------------------
void runTest36_OpeningAndPostRender() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    auto enc = gSuite.ctx.createEncoder("test36_opening");

    render::OpeningParams op{};
    op.time = 3.8f;
    op.titleTime = 13.0f;
    op.reveal = 10.5f;
    op.scroll = 512.0f;
    op.logoFade = 0.0f;
    op.triggerBolts = true;
    op.boltReaction = 1.0f;
    op.townFlash = 1.0f;
    op.useWidescreenTitleAspect = true;
    gSuite.opening.renderToHdr(dev, q, enc, op);

    render::PostParams pp{};
    pp.exposure = 1.15f;
    pp.bloomThreshold = 0.65f;
    pp.bloomStrength = 0.38f;
    pp.lutStrength = 0.65f;
    pp.useCinemaLut = true;
    pp.vignette = 0.30f;
    gSuite.post.render(dev, q, enc, gSuite.opening.hdrColorView(),
                       gSuite.sceneTex.defaultView(), wgpu::TextureFormat::RGBA8Unorm, pp);

    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, gSuite.sceneTex, 0, 0,
        [](bool ok, const std::vector<uint8_t>& px) {
            if (!ok || px.size() < kOutW * kOutH * 4u) {
                reportFail("opening_storm_bolts_title_and_post_render", "readback failed");
                finishSuite();
                return;
            }
#ifdef __EMSCRIPTEN__
            js_store_opening_pixels(px.data(), static_cast<int>(kOutW * kOutH * 4u),
                                    static_cast<int>(kOutW), static_cast<int>(kOutH));
#endif
            size_t lit = 0u, titleBandBright = 0u;
            std::set<uint32_t> quantized;
            for (uint32_t y = 0; y < kOutH; ++y) {
                for (uint32_t x = 0; x < kOutW; ++x) {
                    const size_t i = (static_cast<size_t>(y) * kOutW + x) * 4u;
                    const uint8_t r = px[i + 0], g = px[i + 1], b = px[i + 2];
                    const int sum = static_cast<int>(r) + g + b;
                    if (sum > 18) ++lit;
                    if (y >= 40u && y <= 190u && sum > 340) ++titleBandBright;
                    if (quantized.size() < 512u) {
                        quantized.insert(((r >> 3) << 10) | ((g >> 3) << 5) | (b >> 3));
                    }
                }
            }
            std::printf("  [opening] lit=%zu/%u titleBandBright=%zu distinct=%zu\n",
                        lit, kOutW * kOutH, titleBandBright, quantized.size());
            if (lit > 100000u && titleBandBright > 2500u && quantized.size() > 128u) {
                reportPass("opening_storm_bolts_title_and_post_render");
                runTest37_PostBloomAndLutDelta();
            } else {
                reportFail("opening_storm_bolts_title_and_post_render", "insufficient opening/title pixels");
                finishSuite();
            }
        });
}

// -----------------------------------------------------------------------------
// Test 37: post_bloom_and_3d_lut_delta
// -----------------------------------------------------------------------------
void runTest37_PostBloomAndLutDelta() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    struct PostTestState {
        std::vector<uint8_t> basePx;
        std::vector<uint8_t> bloomPx;
        std::vector<uint8_t> lutPx;
        int done = 0;
    };
    auto st = std::make_shared<PostTestState>();
    auto makeRt = [&](const char* label) {
        return std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
            dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH,
                                       .format = gfx_wgpu::GlFormat::RGBA8,
                                       .renderAttachment = true, .sampled = false,
                                       .copySrc = true, .copyDst = false, .label = label}));
    };
    auto rt0 = makeRt("t37_base");
    auto rt1 = makeRt("t37_bloom");
    auto rt2 = makeRt("t37_lut");

    auto checkDone = [st, rt0, rt1, rt2]() {
        if (++st->done < 3) return;
        const size_t diffBloom = countPixelDiff(st->basePx, st->bloomPx, 4);
        const size_t diffLut = countPixelDiff(st->basePx, st->lutPx, 4);
        std::printf("  [post] diffBloom=%zu diffLut=%zu\n", diffBloom, diffLut);
        if (diffBloom > 10000u && diffLut > 40000u) {
            reportPass("post_bloom_and_3d_lut_delta");
            runTest38_UiOverlayRender();
        } else {
            reportFail("post_bloom_and_3d_lut_delta", "bloom or 3D LUT delta too small");
            finishSuite();
        }
    };

    auto runPost = [&](const char* label, float bloomStr, bool cinemaLut,
                       const std::shared_ptr<gfx_wgpu::Texture>& rt, std::vector<uint8_t>* outPx) {
        render::PostParams pp{};
        pp.exposure = 1.25f;
        pp.bloomThreshold = 0.50f;
        pp.bloomStrength = bloomStr;
        pp.lutStrength = 1.0f;
        pp.useCinemaLut = cinemaLut;
        pp.vignette = 0.0f;
        auto enc = gSuite.ctx.createEncoder(label);
        gSuite.post.render(dev, q, enc, gSuite.opening.hdrColorView(),
                           rt->defaultView(), wgpu::TextureFormat::RGBA8Unorm, pp);
        gfx_wgpu::ReadbackPool::readTexture2D(
            dev, q, enc, *rt, 0, 0,
            [outPx, checkDone](bool ok, const std::vector<uint8_t>& d) {
                if (ok && d.size() >= kOutW * kOutH * 4u) *outPx = d;
                checkDone();
            });
    };

    runPost("t37_base",  0.0f,  false, rt0, &st->basePx);
    runPost("t37_bloom", 0.95f, false, rt1, &st->bloomPx);
    runPost("t37_lut",   0.0f,  true,  rt2, &st->lutPx);
}

// -----------------------------------------------------------------------------
// Test 38: ui_frosted_backdrop_and_freetype_overlay
// -----------------------------------------------------------------------------
void runTest38_UiOverlayRender() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    struct UiTestState {
        std::vector<uint8_t> scenePx;
        std::vector<uint8_t> uiPx;
        int done = 0;
    };
    auto st = std::make_shared<UiTestState>();

    auto checkDone = [st]() {
        if (++st->done < 2) return;
        const size_t diffUi = countPixelDiff(st->scenePx, st->uiPx, 6);
        size_t panelTextBright = 0u;
        for (uint32_t y = 175u; y <= 295u; ++y) {
            for (uint32_t x = 90u; x <= 422u; ++x) {
                const size_t i = (static_cast<size_t>(y) * kOutW + x) * 4u;
                if (static_cast<int>(st->uiPx[i + 0]) + st->uiPx[i + 1] + st->uiPx[i + 2] > 500) {
                    ++panelTextBright;
                }
            }
        }
#ifdef __EMSCRIPTEN__
        js_store_ui_pixels(st->uiPx.data(), static_cast<int>(kOutW * kOutH * 4u),
                           static_cast<int>(kOutW), static_cast<int>(kOutH));
#endif
        std::printf("  [ui] diffUi=%zu panelTextBright=%zu\n", diffUi, panelTextBright);
        if (diffUi > 40000u && panelTextBright > 300u) {
            reportPass("ui_frosted_backdrop_and_freetype_overlay");
            runTest39_SurfacePresentAndRomBoot();
        } else {
            reportFail("ui_frosted_backdrop_and_freetype_overlay", "UI overlay delta or text too faint");
            finishSuite();
        }
    };

    // Read clean scene pixels
    {
        auto enc = gSuite.ctx.createEncoder("t38_clean");
        gfx_wgpu::ReadbackPool::readTexture2D(
            dev, q, enc, gSuite.sceneTex, 0, 0,
            [st, checkDone](bool ok, const std::vector<uint8_t>& d) {
                if (ok && d.size() >= kOutW * kOutH * 4u) st->scenePx = d;
                checkDone();
            });
    }

    // Copy scene -> copyTex, then blur sceneTex & composite frosted backdrop + dialog + text onto copyTex
    {
        auto enc = gSuite.ctx.createEncoder("t38_ui");
        wgpu::TexelCopyTextureInfo src{}; src.texture = gSuite.sceneTex.handle();
        wgpu::TexelCopyTextureInfo dst{}; dst.texture = gSuite.copyTex.handle();
        wgpu::Extent3D ext{kOutW, kOutH, 1u};
        enc.CopyTextureToTexture(&src, &dst, &ext);

        gSuite.uiOverlay.beginBatch();
        gSuite.uiOverlay.addRoundedRect(76.0f, 166.0f, 360.0f, 138.0f, 14.0f, 0.72f, 0.80f, 0.96f, 0.90f);
        gSuite.uiOverlay.addRoundedRect(79.0f, 169.0f, 354.0f, 132.0f, 12.0f, 0.08f, 0.13f, 0.28f, 0.92f);
        gSuite.uiOverlay.addTextUtf8("FF6 HD-2D WebGPU", 104.0f, 186.0f, 2.0f, 1.0f, 0.96f, 0.82f, 1.0f);
        gSuite.uiOverlay.addTextUtf8("\xe3\x83\x95\xe3\x82\xa1\xe3\x82\xa4\xe3\x83\x8a\xe3\x83\xab\xe3\x83\x95\xe3\x82\xa1\xe3\x83\xb3\xe3\x82\xbf\xe3\x82\xb8\xe3\x83\xbcVI",
                                     104.0f, 222.0f, 1.5f, 0.86f, 0.93f, 1.0f, 1.0f);
        gSuite.uiOverlay.addTextUtf8("F2: HD-2D/2D  F3/Tab: Menu  F4: Opening", 104.0f, 258.0f, 1.0f, 0.70f, 0.80f, 0.96f, 1.0f);
        gSuite.uiOverlay.render(dev, q, enc, gSuite.sceneTex.defaultView(),
                                gSuite.copyTex.defaultView(), wgpu::TextureFormat::RGBA8Unorm,
                                0.72f, 0.55f);

        gfx_wgpu::ReadbackPool::readTexture2D(
            dev, q, enc, gSuite.copyTex, 0, 0,
            [st, checkDone](bool ok, const std::vector<uint8_t>& d) {
                if (ok && d.size() >= kOutW * kOutH * 4u) st->uiPx = d;
                checkDone();
            });
    }
}

// -----------------------------------------------------------------------------
// Test 39: showcase_surface_present_and_rom_boot
// -----------------------------------------------------------------------------
bool presentTick(double /*t*/, void* /*u*/) {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    wgpu::TextureView view = gSuite.ctx.acquireSurfaceView();
    if (!view) {
        reportFail("showcase_surface_present_and_rom_boot", "acquireSurfaceView returned null");
        finishSuite();
        return false;
    }

    gSuite.animTime += 0.08f;
    render::OpeningParams op{};
    op.time = gSuite.animTime;
    op.reveal = 0.2f;
    op.scroll = 14.0f + gSuite.surfacePresented * 3.0f;
    op.triggerBolts = true;

    render::PostParams pp{};
    pp.exposure = 1.25f;
    pp.bloomThreshold = 0.55f;
    pp.bloomStrength = 0.45f;
    pp.lutStrength = 0.65f;
    pp.useCinemaLut = true;

    auto enc = gSuite.ctx.createEncoder("t39_present");
    gSuite.opening.renderToHdr(dev, q, enc, op);
    gSuite.post.render(dev, q, enc, gSuite.opening.hdrColorView(),
                       view, gSuite.surfaceFormat, pp);
    gSuite.ctx.submit(enc);

    if (++gSuite.surfacePresented < 5) return true;

    const int errCount = gSuite.ctx.uncapturedErrorCount();
    std::printf("  [present] presented=%d romLoaded=%d fmt=%u wgpuErrors=%d\n",
                gSuite.surfacePresented, gSuite.emu.isLoaded() ? 1 : 0,
                static_cast<unsigned>(gSuite.surfaceFormat), errCount);
    if (gSuite.emu.isLoaded() && errCount == 0) {
        reportPass("showcase_surface_present_and_rom_boot");
    } else {
        reportFail("showcase_surface_present_and_rom_boot", "ROM boot or WebGPU error check failed");
    }
    finishSuite();
    return false;
}

void runTest39_SurfacePresentAndRomBoot() {
#ifdef __EMSCRIPTEN__
    js_fetch_test_rom();
#else
    presentTick(0.0, nullptr);
#endif
}

}  // namespace

#ifdef __EMSCRIPTEN__
extern "C" {
EMSCRIPTEN_KEEPALIVE void ff6_test5e_rom_ready(const uint8_t* romData, int romSize) {
    gSuite.emu.init();
    gSuite.snap = std::make_unique<emu::FrameSnapshot>();
    const bool loaded = gSuite.emu.loadRom(romData, static_cast<size_t>(romSize));
    if (loaded) {
        for (int i = 0; i < 4; ++i) {
            gSuite.emu.runFrame(*gSuite.snap, gSuite.audioBuf);
        }
    }
    gSuite.surfacePresented = 0;
    emscripten_request_animation_frame_loop(&presentTick, nullptr);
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
        runTest35_DecodeAndInit();
    });
    return 0;
}

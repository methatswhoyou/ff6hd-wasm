#include <SDL3/SDL.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "font_atlas.hpp"
#include "web_app_loop.hpp"
#include "web_audio.hpp"
#include "web_dialogs.hpp"
#include "web_storage.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

namespace {

constexpr const char* kExpectedConfig = "rom=ff6.sfc\nmute=0\n";

std::vector<uint8_t> makeExpectedSram() {
    std::vector<uint8_t> out(256u);
    for (size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<uint8_t>(i ^ 0xA5u);
    }
    return out;
}

std::vector<uint8_t> makeExpectedRom() {
    const std::string hdr = "FF6TESTROM";
    std::vector<uint8_t> out;
    out.reserve(hdr.size() + 64u);
    for (char c : hdr) out.push_back(static_cast<uint8_t>(c));
    for (uint8_t i = 0; i < 64u; ++i) out.push_back(i);
    return out;
}

struct SuiteState {
    gfx_wgpu::Context ctx;
    platform::AudioSink audio;
    platform::FontAtlas atlas;
    platform::TextRenderer textRenderer;
    platform::WebAppLoop loop;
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
        std::printf("ALL_PHASE4_TESTS_PASSED (5/5)\n");
    } else {
        std::printf("PHASE4_SUITE_DONE passed=%d failed=%d\n", gSuite.passed, gSuite.failed);
    }
    std::fflush(stdout);
}

int getStepMode() {
#ifdef __EMSCRIPTEN__
    return EM_ASM_INT({
        const qs = new URLSearchParams(window.location.search);
        return qs.get('phase4_step') === 'write' ? 1 : 2;
    });
#else
    return 1;
#endif
}

void runTest11_FilePickerAndSaveDownload();
void runTest12_Sdl3WebAudioStream();
void runTest13_FreeTypeAtlasAndGpuText();
void runTest14_MainLoopAndProcessStub();

// -----------------------------------------------------------------------------
// Pass 1 (?phase4_step=write): write config + SRAM into IDBFS and flush
// -----------------------------------------------------------------------------
void runWritePass() {
    platform::initStorageAsync([](bool ok) {
        if (!ok) {
            std::printf("IDBFS_WRITE_FAIL mount_or_sync_failed\n");
            std::fflush(stdout);
            return;
        }
        const auto sram = makeExpectedSram();
        const bool cfgOk = platform::writeFileBytes(
            platform::configPath(), kExpectedConfig, std::strlen(kExpectedConfig));
        const bool sramOk = platform::writeFileBytes(
            platform::sramPath("ff6"), sram.data(), sram.size());
        if (!cfgOk || !sramOk) {
            std::printf("IDBFS_WRITE_FAIL file_write_failed\n");
            std::fflush(stdout);
            return;
        }
        platform::syncToDiskAsync([](bool syncOk) {
            std::printf("%s\n", syncOk ? "IDBFS_WRITE_DONE" : "IDBFS_WRITE_FAIL sync_failed");
            std::fflush(stdout);
        });
    });
}

// -----------------------------------------------------------------------------
// Test 10: idbfs_persist_across_reload
// -----------------------------------------------------------------------------
void runTest10_IdbfsPersistAcrossReload() {
    platform::initStorageAsync([](bool ok) {
        if (!ok) {
            reportFail("idbfs_persist_across_reload", "initStorageAsync failed");
            runTest11_FilePickerAndSaveDownload();
            return;
        }
        std::vector<uint8_t> cfgBytes;
        std::vector<uint8_t> sramBytes;
        const bool cfgRead = platform::readFileBytes(platform::configPath(), cfgBytes);
        const bool sramRead = platform::readFileBytes(platform::sramPath("ff6"), sramBytes);
        const std::string cfgStr(cfgBytes.begin(), cfgBytes.end());
        const auto expectedSram = makeExpectedSram();

        if (!cfgRead || cfgStr != kExpectedConfig) {
            reportFail("idbfs_persist_across_reload", "config mismatch: got [" + cfgStr + "]");
        } else if (!sramRead || sramBytes != expectedSram) {
            reportFail("idbfs_persist_across_reload",
                       "sram mismatch: size=" + std::to_string(sramBytes.size()));
        } else {
            std::printf("  [idbfs] cfg=%zuB sram=%zuB persisted across reload\n",
                        cfgBytes.size(), sramBytes.size());
            reportPass("idbfs_persist_across_reload");
        }
        runTest11_FilePickerAndSaveDownload();
    });
}

// -----------------------------------------------------------------------------
// Test 11: browser_file_picker_and_save_download
// -----------------------------------------------------------------------------
void runTest11_FilePickerAndSaveDownload() {
    platform::showNotification("Phase 4", "Waiting for ROM file picker...");
    platform::showOpenFileDialog(
        ".sfc,.smc,.zip", platform::romCacheDir(),
        [](bool ok, const platform::PickedFile& file) {
            const auto expectedRom = makeExpectedRom();
            if (!ok) {
                reportFail("browser_file_picker_and_save_download", "file picker returned false");
            } else if (file.name != "test_ff6.sfc") {
                reportFail("browser_file_picker_and_save_download", "unexpected name: " + file.name);
            } else if (!platform::fileExists(file.virtualPath)) {
                reportFail("browser_file_picker_and_save_download", "missing in FS: " + file.virtualPath);
            } else if (file.bytes != expectedRom) {
                reportFail("browser_file_picker_and_save_download",
                           "ROM bytes mismatch: got size=" + std::to_string(file.bytes.size()));
            } else {
                const auto sram = makeExpectedSram();
                platform::showSaveFileDialog("ff6_export.srm", sram.data(), sram.size());
                std::printf("  [dialogs] picked=%s (%zuB) export=ff6_export.srm (%zuB)\n",
                            file.name.c_str(), file.bytes.size(), sram.size());
                reportPass("browser_file_picker_and_save_download");
            }
            runTest12_Sdl3WebAudioStream();
        });

    // Signal Playwright that the <input id="ff6-file-input"> change listener is armed.
    std::printf("READY_FOR_FILE_PICK\n");
    std::fflush(stdout);
}

// -----------------------------------------------------------------------------
// Test 12: sdl3_web_audio_stream
// -----------------------------------------------------------------------------
void runTest12_Sdl3WebAudioStream() {
    if (!gSuite.audio.init(48000, 2) || !gSuite.audio.isOpen()) {
        reportFail("sdl3_web_audio_stream", "AudioSink::init failed");
        runTest13_FreeTypeAtlasAndGpuText();
        return;
    }

    // Generate 2048 stereo frames of 440 Hz sine wave (int16)
    constexpr size_t kFrames = 2048u;
    std::vector<int16_t> pcm(kFrames * 2u);
    constexpr double kPi = 3.14159265358979323846;
    for (size_t i = 0; i < kFrames; ++i) {
        const double t = static_cast<double>(i) / 48000.0;
        const int16_t s = static_cast<int16_t>(std::sin(2.0 * kPi * 440.0 * t) * 8000.0);
        pcm[i * 2u + 0u] = s;
        pcm[i * 2u + 1u] = s;
    }

    const bool pushed = gSuite.audio.pushSamples(pcm.data(), kFrames);
    const int queuedBeforeClear = gSuite.audio.queuedBytes();
    gSuite.audio.clear();
    const int queuedAfterClear = gSuite.audio.queuedBytes();

    gSuite.audio.setMuted(true);
    const bool mutedOk = gSuite.audio.isMuted() && gSuite.audio.pushSamples(pcm.data(), kFrames) &&
                         gSuite.audio.queuedBytes() == 0;
    gSuite.audio.setMuted(false);

    std::printf("  [audio] rate=%d ch=%d queuedBefore=%d queuedAfter=%d mutedOk=%d\n",
                gSuite.audio.sampleRate(), gSuite.audio.channels(),
                queuedBeforeClear, queuedAfterClear, mutedOk ? 1 : 0);

    if (!pushed || queuedBeforeClear <= 0 || queuedAfterClear != 0 || !mutedOk) {
        reportFail("sdl3_web_audio_stream", "audio stream assertion failed");
    } else {
        reportPass("sdl3_web_audio_stream");
    }
    runTest13_FreeTypeAtlasAndGpuText();
}

// -----------------------------------------------------------------------------
// Test 13: freetype_japanese_atlas_and_gpu_text
// -----------------------------------------------------------------------------
void runTest13_FreeTypeAtlasAndGpuText() {
    std::vector<uint8_t> ttf;
    if (!platform::readFileBytes("/assets/fonts/ui-japanese.ttf", ttf)) {
        reportFail("freetype_japanese_atlas_and_gpu_text", "failed to read embedded ui-japanese.ttf");
        runTest14_MainLoopAndProcessStub();
        return;
    }
    if (!gSuite.atlas.buildFromMemory(ttf.data(), ttf.size(), 12u, 1024u)) {
        reportFail("freetype_japanese_atlas_and_gpu_text", "FontAtlas::buildFromMemory failed");
        runTest14_MainLoopAndProcessStub();
        return;
    }

    auto hasNonEmpty = [](uint32_t cp) -> bool {
        const auto* gm = gSuite.atlas.findGlyph(cp);
        return gm != nullptr && gm->w > 0 && gm->h > 0;
    };
    const bool glyphsOk = gSuite.atlas.glyphCount() >= 7000u &&
                          hasNonEmpty('F') && hasNonEmpty('6') &&
                          hasNonEmpty(0x30D5u) &&  // フ
                          hasNonEmpty(0x30A1u) &&  // ァ
                          hasNonEmpty(0x30A4u);    // イ

    if (!glyphsOk) {
        reportFail("freetype_japanese_atlas_and_gpu_text",
                   "glyph validation failed: count=" + std::to_string(gSuite.atlas.glyphCount()));
        runTest14_MainLoopAndProcessStub();
        return;
    }

    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();
    if (!gSuite.textRenderer.init(dev, q, gSuite.atlas, wgpu::TextureFormat::RGBA8Unorm)) {
        reportFail("freetype_japanese_atlas_and_gpu_text", "TextRenderer::init failed");
        runTest14_MainLoopAndProcessStub();
        return;
    }

    constexpr uint32_t kW = 256u, kH = 64u;
    auto colorTex = std::make_shared<gfx_wgpu::Texture>(gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{
                 .width = kW,
                 .height = kH,
                 .format = gfx_wgpu::GlFormat::RGBA8,
                 .renderAttachment = true,
                 .sampled = false,
                 .copySrc = true,
                 .copyDst = false,
                 .label = "text_test_rt",
             }));

    auto enc = gSuite.ctx.createEncoder("test13_text");
    {
        wgpu::RenderPassColorAttachment ca{};
        ca.view = colorTex->defaultView();
        ca.loadOp = wgpu::LoadOp::Clear;
        ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpDesc{};
        rpDesc.colorAttachmentCount = 1;
        rpDesc.colorAttachments = &ca;
        auto pass = enc.BeginRenderPass(&rpDesc);

        const float white[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        // UTF-8 bytes for "FF6 ファイナル"
        const std::string label = "FF6 \xE3\x83\x95\xE3\x82\xA1\xE3\x82\xA4\xE3\x83\x8A\xE3\x83\xAB";
        gSuite.textRenderer.drawUtf8(dev, q, pass, label, 8.0f, 12.0f, 2.0f, kW, kH, white);
        pass.End();
    }

    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, *colorTex, 0, 0,
        [colorTex](bool ok, const std::vector<uint8_t>& d) {
            if (!ok || d.size() < kW * kH * 4u) {
                reportFail("freetype_japanese_atlas_and_gpu_text", "readback failed");
                runTest14_MainLoopAndProcessStub();
                return;
            }
            uint32_t litPixels = 0;
            for (uint32_t i = 0; i < kW * kH; ++i) {
                const uint8_t r = d[i * 4u + 0u];
                const uint8_t g = d[i * 4u + 1u];
                const uint8_t b = d[i * 4u + 2u];
                if (r > 128u && g > 128u && b > 128u) ++litPixels;
            }
            const bool bgBlack = (d[0] == 0u && d[1] == 0u && d[2] == 0u && d[3] == 255u) &&
                                 (d[((kH - 1u) * kW + (kW - 1u)) * 4u + 0u] == 0u) &&
                                 (d[((kH - 1u) * kW + (kW - 1u)) * 4u + 3u] == 255u);
            std::printf("  [font] glyphs=%u atlas=%ux%u litPixels=%u bgBlack=%d\n",
                        gSuite.atlas.glyphCount(), gSuite.atlas.width(), gSuite.atlas.height(),
                        litPixels, bgBlack ? 1 : 0);
            if (litPixels > 50u && bgBlack) {
                reportPass("freetype_japanese_atlas_and_gpu_text");
            } else {
                reportFail("freetype_japanese_atlas_and_gpu_text",
                           "unexpected text raster output: litPixels=" + std::to_string(litPixels));
            }
            runTest14_MainLoopAndProcessStub();
        });
}

// -----------------------------------------------------------------------------
// Test 14: main_loop_ticks_and_process_stub
// -----------------------------------------------------------------------------
void runTest14_MainLoopAndProcessStub() {
    gSuite.loop.attachAudio(&gSuite.audio);
    auto lastIdx = std::make_shared<int64_t>(-1);
    auto badTick = std::make_shared<bool>(false);

    gSuite.loop.start([lastIdx, badTick](double dt, uint64_t frameIndex) {
        if (static_cast<int64_t>(frameIndex) != *lastIdx + 1 || dt < 0.0 || dt > 0.1001) {
            *badTick = true;
        }
        *lastIdx = static_cast<int64_t>(frameIndex);

        if (frameIndex == 4u) {
            gSuite.loop.stop();
            const bool stubOk = !platform::WebProcessStub::supported();
            std::printf("  [loop] ticks=5 lastFrame=%llu lastDt=%.4f processStub=%d\n",
                        static_cast<unsigned long long>(frameIndex), dt, stubOk ? 1 : 0);
            if (!*badTick && stubOk && !gSuite.loop.isRunning()) {
                reportPass("main_loop_ticks_and_process_stub");
            } else {
                reportFail("main_loop_ticks_and_process_stub", "loop or stub assertion failed");
            }
            finishSuite();
        }
    });
}

}  // namespace

int main() {
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO)) {
        std::printf("TEST_FAIL sdl_init: %s\n", SDL_GetError());
        return 1;
    }

    const int step = getStepMode();
    if (step == 1) {
        runWritePass();
        return 0;
    }

    gSuite.ctx.initAsync(nullptr, [](bool ok, const std::string& err) {
        if (!ok) {
            std::printf("TEST_FAIL wgpu_init: %s\n", err.c_str());
            std::fflush(stdout);
            return;
        }
        runTest10_IdbfsPersistAcrossReload();
    });

    return 0;
}

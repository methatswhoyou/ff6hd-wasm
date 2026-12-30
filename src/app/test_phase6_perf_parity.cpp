#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "../emu/snes_emulator.hpp"
#include "../ff6/battle_state.hpp"
#include "../ff6/field_geometry.hpp"
#include "../ff6/field_tiles.hpp"
#include "../ff6/game_state.hpp"
#include "../ff6/world_state.hpp"
#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
#include "../gfx_wgpu/wgpu_resources.hpp"
#include "../platform/font_atlas.hpp"
#include "../platform/web_storage.hpp"
#include "../render/battle_renderer.hpp"
#include "../render/field_renderer.hpp"
#include "../render/flat2d_renderer.hpp"
#include "../render/opening_renderer.hpp"
#include "../render/post_pipeline.hpp"
#include "../render/snes_gpu_state.hpp"
#include "../render/ui_overlay.hpp"
#include "../render/world_renderer.hpp"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>

EM_JS(void, js_fetch_test_rom, (), {
    fetch("/work/roms/ff3_us_rev1.sfc")
        .then(r => {
            if (!r.ok) throw new Error("HTTP " + r.status);
            return r.arrayBuffer();
        })
        .then(buf => {
            const bytes = new Uint8Array(buf);
            const ptr = Module._malloc(bytes.length);
            HEAPU8.set(bytes, ptr);
            Module.ccall("ff6_test6_rom_ready", null, ["number", "number"], [ptr, bytes.length]);
            Module._free(ptr);
        })
        .catch(err => {
            console.error("[test6] Failed fetching test ROM:", err);
            Module.print("TEST_FAIL rom_fetch: " + err);
        });
});
#endif

namespace {

constexpr uint32_t kOutW = 512u;
constexpr uint32_t kOutH = 448u;
constexpr uint32_t kTotalTests = 3u;

std::string readTextFile(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

uint64_t fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

struct SuiteState {
    gfx_wgpu::Context ctx;
    emu::Emulator emu;
    std::unique_ptr<emu::FrameSnapshot> snap;
    std::vector<int16_t> audioBuf;

    ff6::FieldTileDatabase tileDb;
    ff6::FieldGeometryBuilder geoBuilder;
    ff6::FieldMesh fieldMesh;
    ff6::WorldLutData worldLut;
    ff6::BattleSceneState battleState;

    render::SnesGpuState snesGpu;
    render::Flat2DRenderer flat2d;
    render::FieldRenderer fieldRenderer;
    render::WorldRenderer worldRenderer;
    render::BattleRenderer battleRenderer;
    render::PostPipeline post;
    render::OpeningRenderer opening;
    render::UiOverlayRenderer uiOverlay;
    platform::FontAtlas font;

    gfx_wgpu::Texture targetRgba;
    wgpu::Texture targetBgraTex;
    wgpu::TextureView targetBgraView;
    gfx_wgpu::Texture overlaySrc;
    gfx_wgpu::Texture flat256Tex;

    int passed = 0;
    int failed = 0;
    double emuFlatMs = 0.0;
    double showcaseMs = 0.0;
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
    if (gSuite.failed == 0 && gSuite.passed == static_cast<int>(kTotalTests)) {
        std::printf("ALL_PHASE6_WASM_TESTS_PASSED (%d/%u)\n", gSuite.passed, kTotalTests);
    }
    std::printf("PHASE6_SUITE_DONE passed=%d failed=%d\n", gSuite.passed, gSuite.failed);
    std::fflush(stdout);
}

uint64_t totalBindGroupCreates() {
    return gSuite.flat2d.bindGroupCreateCount() +
           gSuite.fieldRenderer.bindGroupCreateCount() +
           gSuite.worldRenderer.bindGroupCreateCount() +
           gSuite.battleRenderer.bindGroupCreateCount() +
           gSuite.post.bindGroupCreateCount() +
           gSuite.uiOverlay.bindGroupCreateCount() +
           gSuite.opening.bindGroupCreateCount();
}

uint64_t totalPipelineCreates() {
    return gSuite.flat2d.pipelineCreateCount() +
           gSuite.fieldRenderer.pipelineCreateCount() +
           gSuite.worldRenderer.pipelineCreateCount() +
           gSuite.battleRenderer.pipelineCreateCount() +
           gSuite.post.pipelineCreateCount() +
           gSuite.uiOverlay.pipelineCreateCount() +
           gSuite.opening.pipelineCreateCount();
}

bool initAllRenderers() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.tileDb.loadFromDirectory("/game");
    gSuite.snesGpu.init(dev);

    const std::string vs = readTextFile("/wgsl/common_fullscreen.vert.wgsl");
    const std::string fs = readTextFile("/wgsl/flat2d.frag.wgsl");
    const std::string cs = readTextFile("/wgsl/aa_native.comp.wgsl");
    if (!gSuite.flat2d.init(dev, vs.c_str(), fs.c_str(), cs.c_str(), wgpu::TextureFormat::RGBA8Unorm)) {
        return false;
    }

    const std::string blobVs = readTextFile("/wgsl/field_blob.vert.wgsl");
    const std::string blobFs = readTextFile("/wgsl/field_blob.frag.wgsl");
    if (!gSuite.fieldRenderer.init(dev, blobVs.c_str(), blobFs.c_str(), kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        return false;
    }

    const std::string wHfClass = readTextFile("/wgsl/world_hf_classify.comp.wgsl");
    const std::string wHfBlur  = readTextFile("/wgsl/world_hf_blur.comp.wgsl");
    const std::string wHfComb  = readTextFile("/wgsl/world_hf_combine.comp.wgsl");
    const std::string wSky     = readTextFile("/wgsl/world_sky.frag.wgsl");
    const std::string wDepth   = readTextFile("/wgsl/world_depth.frag.wgsl");
    const std::string wTerr    = readTextFile("/wgsl/world_terrain.frag.wgsl");
    const std::string wBlobV   = readTextFile("/wgsl/world_blob.vert.wgsl");
    const std::string wBlobF   = readTextFile("/wgsl/world_blob.frag.wgsl");
    render::WorldShaderSources ws{};
    ws.hfClassifyComp = wHfClass.c_str();
    ws.hfBlurComp     = wHfBlur.c_str();
    ws.hfCombineComp  = wHfComb.c_str();
    ws.fullscreenVert = vs.c_str();
    ws.skyFrag        = wSky.c_str();
    ws.depthFrag      = wDepth.c_str();
    ws.terrainFrag    = wTerr.c_str();
    ws.blobVert       = wBlobV.c_str();
    ws.blobFrag       = wBlobF.c_str();
    if (!gSuite.worldRenderer.init(dev, ws, kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        return false;
    }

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
    render::BattleShaderSources bs{};
    bs.fullscreenVert     = vs.c_str();
    bs.blobVert           = bBlobV.c_str();
    bs.blobFrag           = bBlobF.c_str();
    bs.shaftVert          = bShaftV.c_str();
    bs.shaftFrag          = bShaftF.c_str();
    bs.particleVert       = bPartV.c_str();
    bs.particleFrag       = bPartF.c_str();
    bs.spellVert          = bSpellV.c_str();
    bs.spellElementalFrag = bSpellF.c_str();
    bs.frostFrag          = bFrostF.c_str();
    bs.glowFrag           = bGlowF.c_str();
    if (!gSuite.battleRenderer.init(dev, bs, kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        return false;
    }

    const std::string pDown  = readTextFile("/wgsl/post_bloom_down.frag.wgsl");
    const std::string pUp    = readTextFile("/wgsl/post_bloom_up.frag.wgsl");
    const std::string pFinal = readTextFile("/wgsl/post_final.frag.wgsl");
    if (!gSuite.post.init(dev, pDown.c_str(), pUp.c_str(), pFinal.c_str(), kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        return false;
    }

    std::vector<uint8_t> sdfPng;
    render::DecodedGrayPng sdf;
    if (!platform::readFileBytes("/assets/opening/title-sdf.png", sdfPng) ||
        !render::decodeGrayscalePng(sdfPng.data(), sdfPng.size(), sdf)) {
        return false;
    }
    const std::string oClouds = readTextFile("/wgsl/opening_storm_clouds.frag.wgsl");
    const std::string oBolts  = readTextFile("/wgsl/opening_storm_bolts.frag.wgsl");
    const std::string oTitle  = readTextFile("/wgsl/opening_title_logo.frag.wgsl");
    render::OpeningShaderSources os{};
    os.fullscreenVert  = vs.c_str();
    os.stormCloudsFrag = oClouds.c_str();
    os.stormBoltsFrag  = oBolts.c_str();
    os.titleLogoFrag   = oTitle.c_str();
    if (!gSuite.opening.init(dev, q, os, sdf, kOutW, kOutH)) {
        return false;
    }

    std::vector<uint8_t> ttf;
    if (!platform::readFileBytes("/assets/fonts/ui-japanese.ttf", ttf) ||
        !gSuite.font.buildFromMemory(ttf.data(), ttf.size(), 12u, 1024u)) {
        return false;
    }
    const std::string uBlur = readTextFile("/wgsl/ui_blur.frag.wgsl");
    const std::string uBack = readTextFile("/wgsl/ui_backdrop.frag.wgsl");
    const std::string uVert = readTextFile("/wgsl/ui_ui.vert.wgsl");
    const std::string uFrag = readTextFile("/wgsl/ui_ui.frag.wgsl");
    render::UiShaderSources us{};
    us.blurFrag     = uBlur.c_str();
    us.backdropFrag = uBack.c_str();
    us.uiVert       = uVert.c_str();
    us.uiFrag       = uFrag.c_str();
    if (!gSuite.uiOverlay.init(dev, q, us, kOutW, kOutH, wgpu::TextureFormat::RGBA8Unorm)) {
        return false;
    }
    if (!gSuite.uiOverlay.uploadFontAtlas(dev, q, gSuite.font)) {
        return false;
    }

    gSuite.targetRgba = gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH,
                                   .format = gfx_wgpu::GlFormat::RGBA8,
                                   .renderAttachment = true, .sampled = true,
                                   .copySrc = true, .copyDst = false,
                                   .label = "p6_target_rgba"});
    gSuite.overlaySrc = gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH,
                                   .format = gfx_wgpu::GlFormat::RGBA8,
                                   .renderAttachment = true, .sampled = true,
                                   .copySrc = false, .copyDst = false,
                                   .label = "p6_overlay_src"});
    gSuite.flat256Tex = gfx_wgpu::Texture::create(
        dev, gfx_wgpu::TextureDesc{.width = 256u, .height = 224u,
                                   .format = gfx_wgpu::GlFormat::RGBA8,
                                   .renderAttachment = true, .sampled = false,
                                   .copySrc = true, .copyDst = false,
                                   .label = "p6_flat_256x224"});

    wgpu::TextureDescriptor td{};
    td.size = {kOutW, kOutH, 1u};
    td.format = wgpu::TextureFormat::BGRA8Unorm;
    td.usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::TextureBinding;
    td.dimension = wgpu::TextureDimension::e2D;
    td.mipLevelCount = 1u;
    td.sampleCount = 1u;
    td.label = "p6_target_bgra";
    gSuite.targetBgraTex = dev.CreateTexture(&td);
    gSuite.targetBgraView = gSuite.targetBgraTex.CreateView();

    return gSuite.targetRgba.handle() && gSuite.targetBgraView && gSuite.overlaySrc.handle() && gSuite.flat256Tex.handle();
}

void prepareSceneInputs() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    const ff6::FieldMapState mapState = ff6::extractFieldMapState(*gSuite.snap);
    gSuite.geoBuilder.build(*gSuite.snap, mapState, gSuite.tileDb, gSuite.fieldMesh);
    if (gSuite.fieldMesh.indices.empty()) {
        gSuite.fieldMesh.vertices = {
            {-16.0f, 0.0f, -16.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
            { 16.0f, 0.0f, -16.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
            { 16.0f, 0.0f,  16.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
            {-16.0f, 0.0f,  16.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f},
        };
        gSuite.fieldMesh.indices = {0, 1, 2, 0, 2, 3};
    }
    if (gSuite.fieldMesh.spriteIndices.empty()) {
        gSuite.fieldMesh.spriteVerts = {
            {-8.0f,  0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 4.0f},
            { 8.0f,  0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 4.0f},
            { 8.0f, 16.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 4.0f},
            {-8.0f, 16.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 4.0f},
        };
        gSuite.fieldMesh.spriteIndices = {0, 1, 2, 0, 2, 3};
    }
    if (gSuite.fieldMesh.blobIndices.empty()) {
        gSuite.fieldMesh.blobVerts = {
            {-8.0f, 0.1f, -8.0f, -1.0f, -1.0f},
            { 8.0f, 0.1f, -8.0f,  1.0f, -1.0f},
            { 8.0f, 0.1f,  8.0f,  1.0f,  1.0f},
            {-8.0f, 0.1f,  8.0f, -1.0f,  1.0f},
        };
        gSuite.fieldMesh.blobIndices = {0, 1, 2, 0, 2, 3};
    }

    ff6::buildWorldLut(*gSuite.snap, gSuite.worldLut);
    auto hfEnc = gSuite.ctx.createEncoder("p6_world_hf_init");
    gSuite.worldRenderer.rebuildHeightfield(dev, q, hfEnc, gSuite.snesGpu, gSuite.worldLut);
    gSuite.ctx.submit(hfEnc);

    gSuite.battleState = ff6::BattleSceneState{};
    gSuite.battleState.isBattleMode = true;
    gSuite.battleState.battleBgId = 12;
    gSuite.battleState.formationId = 1;
    ff6::BattleActor hero{};
    hero.worldPos[0] = 56.0f; hero.worldPos[1] = 0.0f; hero.worldPos[2] = 12.0f;
    hero.isParty = true;
    ff6::BattleActor enemy{};
    enemy.worldPos[0] = -56.0f; enemy.worldPos[1] = 0.0f; enemy.worldPos[2] = 8.0f;
    enemy.isParty = false;
    gSuite.battleState.actors = {hero, enemy};
    gSuite.battleState.spell.active = true;
    gSuite.battleState.spell.kind = 11;
    gSuite.battleState.spell.frostActive = true;
    gSuite.battleState.spell.frame = 18.0f;
    gSuite.battleState.spell.size = 1.5f;
}

void renderAllOnce(const wgpu::CommandEncoder& enc,
                   const wgpu::TextureView& targetView,
                   wgpu::TextureFormat targetFmt,
                   bool useCinemaLut) {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.flat2d.dispatchAaNative(dev, q, enc, gSuite.snesGpu, 0u, 0u, 0u, 1u);
    gSuite.flat2d.renderToTarget(dev, q, enc, gSuite.snesGpu, targetView, targetFmt, kOutW, kOutH, 2.0f);

    render::FieldRenderParams fp{};
    fp.camera = render::FieldRenderer::buildObliqueCamera(
        gSuite.fieldMesh.focusWorld[0], gSuite.fieldMesh.focusWorld[1], gSuite.fieldMesh.focusWorld[2], kOutW, kOutH);
    gSuite.fieldRenderer.render(dev, q, enc, gSuite.snesGpu, gSuite.fieldMesh, fp, targetView, targetFmt, kOutW, kOutH);

    render::WorldRenderParams wp{};
    wp.camera = render::WorldRenderer::buildWorldCamera(2048.0f, 6.0f, 2048.0f, 0.0f, ff6::WorldVehicle::Foot, 0.0f, kOutW, kOutH);
    wp.blobs.push_back({2048.0f, 2048.0f, 10.0f, 8.0f, 0.55f, 3.0f, 0.0f, 0.0f});
    wp.sprites.push_back({2048.0f, 2048.0f, 0.0f, 16.0f, 0u, 0u, false, false, true});
    gSuite.worldRenderer.render(dev, q, enc, gSuite.snesGpu, wp, targetView, targetFmt, kOutW, kOutH);

    render::BattleRenderParams bp{};
    bp.camera = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
    bp.time = 1.5f;
    bp.shafts.push_back({{-75.0f, 120.0f, -68.0f}, {-25.0f, 0.0f, 20.0f}, {0.20f, 0.28f, 0.48f}});
    bp.glows.push_back({256.0f, 180.0f, 64.0f, 200.0f, {0.55f, 0.85f, 1.0f}, 80.0f});
    gSuite.battleRenderer.render(dev, q, enc, gSuite.snesGpu, gSuite.battleState, bp, targetView, targetFmt, kOutW, kOutH);

    render::OpeningParams op{};
    op.time = 3.8f;
    op.reveal = 0.2f;
    op.triggerBolts = true;
    render::PostParams pp{};
    pp.useCinemaLut = useCinemaLut;
    pp.bloomStrength = 0.45f;
    pp.lutStrength = 0.65f;
    gSuite.opening.renderToHdr(dev, q, enc, op);
    gSuite.post.render(dev, q, enc, gSuite.opening.hdrColorView(), gSuite.overlaySrc.defaultView(),
                       wgpu::TextureFormat::RGBA8Unorm, pp);

    gSuite.uiOverlay.beginBatch();
    gSuite.uiOverlay.addRoundedRect(64.0f, 152.0f, 384.0f, 156.0f, 14.0f, 0.72f, 0.80f, 0.96f, 0.90f);
    gSuite.uiOverlay.addTextUtf8("Phase 6 Zero-Churn Check", 92.0f, 184.0f, 1.5f, 1.0f, 1.0f, 1.0f, 1.0f);
    gSuite.uiOverlay.render(dev, q, enc, gSuite.overlaySrc.defaultView(), targetView, targetFmt, 0.72f, 0.55f);
}

void runTest42_SaveStateAndSramParity() {
    auto st = gSuite.emu.saveState();
    if (st.empty()) {
        reportFail("savestate_and_sram_deterministic_parity", "saveState returned empty");
        finishSuite();
        return;
    }

    auto run30 = []() -> std::pair<uint64_t, uint64_t> {
        for (int i = 0; i < 30; ++i) {
            const bool startDown = (i >= 5 && i <= 9);
            gSuite.emu.setButton(emu::Button::Start, startDown);
            gSuite.emu.runFrame(*gSuite.snap, gSuite.audioBuf);
        }
        gSuite.emu.setButton(emu::Button::Start, false);
        const uint64_t compHash = fnv1a64(gSuite.snap->compositeRgba.data(), gSuite.snap->compositeRgba.size());
        const uint64_t memHash = fnv1a64(reinterpret_cast<const uint8_t*>(gSuite.snap->snesMemory.data()),
                                         gSuite.snap->snesMemory.size() * sizeof(uint16_t));
        return {compHash, memHash};
    };

    const auto [compA, memA] = run30();
    const bool loaded = gSuite.emu.loadState(st.data(), st.size());
    const auto [compB, memB] = run30();

    std::vector<uint8_t> sramIn(8192u);
    for (size_t i = 0; i < sramIn.size(); ++i) {
        sramIn[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }
    const bool sramLoadOk = gSuite.emu.loadBattery(sramIn.data(), sramIn.size());
    const std::vector<uint8_t> sramOut = gSuite.emu.saveBattery();
    const bool sramMatch = sramLoadOk && sramOut.size() == 8192u && sramOut == sramIn;

    std::printf("  [parity] stateBytes=%zu loaded=%d compA=%016llx compB=%016llx memA=%016llx memB=%016llx sramMatch=%d\n",
                st.size(), loaded ? 1 : 0,
                static_cast<unsigned long long>(compA), static_cast<unsigned long long>(compB),
                static_cast<unsigned long long>(memA), static_cast<unsigned long long>(memB),
                sramMatch ? 1 : 0);

    if (loaded && compA == compB && memA == memB && compA != 0 && sramMatch) {
        reportPass("savestate_and_sram_deterministic_parity");
    } else {
        reportFail("savestate_and_sram_deterministic_parity", "deterministic hash or SRAM mismatch");
    }
    finishSuite();
}

void runTest41_EmulatorParityAndBenchmarks() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    // Ensure GPU state holds frame 787 compositeRgba for parity readback.
    gSuite.snesGpu.upload(q, *gSuite.snap);
    auto expected = std::make_shared<std::array<uint8_t, 256u * 224u * 4u>>(gSuite.snap->compositeRgba);

    auto enc = gSuite.ctx.createEncoder("p6_flat_parity");
    gSuite.flat2d.renderToTarget(dev, q, enc, gSuite.snesGpu, gSuite.flat256Tex.defaultView(),
                                 wgpu::TextureFormat::RGBA8Unorm, 256u, 224u, 2.0f);

    gfx_wgpu::ReadbackPool::readTexture2D(
        dev, q, enc, gSuite.flat256Tex, 0u, 0u,
        [expected](bool ok, const std::vector<uint8_t>& d) {
            auto dev2 = gSuite.ctx.device();
            auto q2 = gSuite.ctx.queue();
            if (!ok || d.size() < 256u * 224u * 4u) {
                reportFail("emulator_parity_and_frame_benchmarks", "readback failed");
                runTest42_SaveStateAndSramParity();
                return;
            }

            uint32_t mismatches = 0;
            uint32_t maxDiff = 0;
            for (size_t i = 0; i < 256u * 224u; ++i) {
                for (size_t c = 0; c < 3u; ++c) {
                    const uint32_t diff = static_cast<uint32_t>(
                        std::abs(static_cast<int>(d[i * 4u + c]) - static_cast<int>((*expected)[i * 4u + c])));
                    if (diff > maxDiff) maxDiff = diff;
                    if (diff > 1u) ++mismatches;
                }
            }

#ifdef __EMSCRIPTEN__
            const double t0 = emscripten_get_now();
#else
            const double t0 = 0.0;
#endif
            for (int i = 0; i < 20; ++i) {
                gSuite.emu.runFrame(*gSuite.snap, gSuite.audioBuf);
                gSuite.snesGpu.upload(q2, *gSuite.snap);
                auto benc = gSuite.ctx.createEncoder("p6_bench_emu");
                gSuite.flat2d.renderToTarget(dev2, q2, benc, gSuite.snesGpu, gSuite.targetRgba.defaultView(),
                                             wgpu::TextureFormat::RGBA8Unorm, kOutW, kOutH, 2.0f);
                gSuite.ctx.submit(benc);
            }
#ifdef __EMSCRIPTEN__
            const double t1 = emscripten_get_now();
#else
            const double t1 = 1.0;
#endif
            gSuite.emuFlatMs = (t1 - t0) / 20.0;

#ifdef __EMSCRIPTEN__
            const double s0 = emscripten_get_now();
#else
            const double s0 = 0.0;
#endif
            for (int i = 0; i < 10; ++i) {
                auto senc = gSuite.ctx.createEncoder("p6_bench_showcase");
                render::OpeningParams op{};
                op.time = 3.8f + i * 0.05f;
                op.reveal = 0.2f;
                op.triggerBolts = true;
                render::PostParams pp{};
                pp.useCinemaLut = true;
                gSuite.opening.renderToHdr(dev2, q2, senc, op);
                gSuite.post.render(dev2, q2, senc, gSuite.opening.hdrColorView(), gSuite.overlaySrc.defaultView(),
                                   wgpu::TextureFormat::RGBA8Unorm, pp);
                gSuite.uiOverlay.beginBatch();
                gSuite.uiOverlay.addRoundedRect(64.0f, 152.0f, 384.0f, 156.0f, 14.0f, 0.72f, 0.80f, 0.96f, 0.90f);
                gSuite.uiOverlay.addTextUtf8("FF6 HD-2D Bench", 92.0f, 184.0f, 1.5f, 1.0f, 1.0f, 1.0f, 1.0f);
                gSuite.uiOverlay.render(dev2, q2, senc, gSuite.overlaySrc.defaultView(),
                                        gSuite.targetRgba.defaultView(), wgpu::TextureFormat::RGBA8Unorm, 0.72f, 0.55f);
                gSuite.ctx.submit(senc);
            }
#ifdef __EMSCRIPTEN__
            const double s1 = emscripten_get_now();
#else
            const double s1 = 1.0;
#endif
            gSuite.showcaseMs = (s1 - s0) / 10.0;

            const uint32_t wgpuErrors = gSuite.ctx.uncapturedErrorCount();
            std::printf("  [bench] mismatches=%u maxDiff=%u emuFlatMs=%.2f showcaseMs=%.2f wgpuErrors=%u\n",
                        mismatches, maxDiff, gSuite.emuFlatMs, gSuite.showcaseMs, wgpuErrors);

            if (mismatches == 0u && gSuite.emuFlatMs > 0.0 && gSuite.showcaseMs > 0.0 && wgpuErrors == 0u) {
                reportPass("emulator_parity_and_frame_benchmarks");
            } else {
                reportFail("emulator_parity_and_frame_benchmarks", "parity mismatch, invalid timing, or WebGPU errors");
            }
            runTest42_SaveStateAndSramParity();
        });
}

void runTest40_ZeroChurn(const uint8_t* romData, int romSize) {
    if (!gSuite.emu.init() || !gSuite.emu.loadRom(romData, static_cast<size_t>(romSize))) {
        reportFail("bindgroup_and_pipeline_zero_churn", "failed to load ROM");
        finishSuite();
        return;
    }

    gSuite.snap = std::make_unique<emu::FrameSnapshot>();
    for (int f = 0; f <= 787; ++f) {
        gSuite.emu.runFrame(*gSuite.snap, gSuite.audioBuf);
    }

    if (!initAllRenderers()) {
        reportFail("bindgroup_and_pipeline_zero_churn", "initAllRenderers failed");
        finishSuite();
        return;
    }

    gSuite.snesGpu.upload(gSuite.ctx.queue(), *gSuite.snap);
    prepareSceneInputs();

    // Warm up both RGBA8 and BGRA8 surface formats and both LUT variants.
    {
        auto wEnc1 = gSuite.ctx.createEncoder("p6_warm_rgba");
        renderAllOnce(wEnc1, gSuite.targetRgba.defaultView(), wgpu::TextureFormat::RGBA8Unorm, false);
        gSuite.ctx.submit(wEnc1);

        auto wEnc2 = gSuite.ctx.createEncoder("p6_warm_bgra");
        renderAllOnce(wEnc2, gSuite.targetBgraView, wgpu::TextureFormat::BGRA8Unorm, true);
        gSuite.ctx.submit(wEnc2);
    }

    const uint64_t bgBefore = totalBindGroupCreates();
    const uint64_t pipeBefore = totalPipelineCreates();

    // Steady-state frames across both formats and LUT modes must create 0 new bind groups or pipelines.
    {
        auto mEnc1 = gSuite.ctx.createEncoder("p6_measure_rgba");
        renderAllOnce(mEnc1, gSuite.targetRgba.defaultView(), wgpu::TextureFormat::RGBA8Unorm, true);
        gSuite.ctx.submit(mEnc1);

        auto mEnc2 = gSuite.ctx.createEncoder("p6_measure_bgra");
        renderAllOnce(mEnc2, gSuite.targetBgraView, wgpu::TextureFormat::BGRA8Unorm, false);
        gSuite.ctx.submit(mEnc2);
    }

    const uint64_t bgAfter = totalBindGroupCreates();
    const uint64_t pipeAfter = totalPipelineCreates();
    const uint64_t deltaBg = bgAfter - bgBefore;
    const uint64_t deltaPipe = pipeAfter - pipeBefore;
    const uint32_t wgpuErrors = gSuite.ctx.uncapturedErrorCount();

    std::printf("  [churn] bgBefore=%llu bgAfter=%llu deltaBg=%llu pipeBefore=%llu pipeAfter=%llu deltaPipe=%llu wgpuErrors=%u\n",
                static_cast<unsigned long long>(bgBefore), static_cast<unsigned long long>(bgAfter),
                static_cast<unsigned long long>(deltaBg),
                static_cast<unsigned long long>(pipeBefore), static_cast<unsigned long long>(pipeAfter),
                static_cast<unsigned long long>(deltaPipe),
                wgpuErrors);

    if (deltaBg == 0u && deltaPipe == 0u && wgpuErrors == 0u) {
        reportPass("bindgroup_and_pipeline_zero_churn");
    } else {
        reportFail("bindgroup_and_pipeline_zero_churn", "steady-state bind group/pipeline churn or WebGPU error");
    }

    runTest41_EmulatorParityAndBenchmarks();
}

}  // namespace

#ifdef __EMSCRIPTEN__
extern "C" {

EMSCRIPTEN_KEEPALIVE void ff6_test6_rom_ready(const uint8_t* data, int len) {
    if (!data || len <= 0) {
        reportFail("rom_fetch", "empty ROM buffer");
        finishSuite();
        return;
    }
    runTest40_ZeroChurn(data, len);
}

}  // extern "C"
#endif

int main() {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    gSuite.ctx.initAsync("#canvas", [](bool ok, const std::string& err) {
        if (!ok) {
            reportFail("wgpu_init", err);
            finishSuite();
            return;
        }
        gSuite.ctx.configureSurface(kOutW, kOutH);
#ifdef __EMSCRIPTEN__
        js_fetch_test_rom();
#endif
    });
    return 0;
}

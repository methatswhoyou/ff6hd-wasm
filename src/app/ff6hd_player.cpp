#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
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
#include "../platform/font_atlas.hpp"
#include "../platform/web_app_loop.hpp"
#include "../platform/web_audio.hpp"
#include "../platform/web_dialogs.hpp"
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

EM_JS(void, js_bind_player_buttons, (), {
    const bind = (id, fnName) => {
        const el = document.getElementById(id);
        if (el) {
            el.addEventListener('click', () => {
                Module.ccall(fnName, null, [], []);
            });
        }
    };
    bind('btn-open-rom', 'ff6_player_open_rom');
    bind('btn-export-save', 'ff6_player_export_save');
    bind('btn-toggle-mute', 'ff6_player_toggle_mute');
    bind('btn-save-state', 'ff6_player_save_state');
    bind('btn-load-state', 'ff6_player_load_state');
    bind('btn-toggle-hd2d', 'ff6_player_toggle_hd2d');
    bind('btn-toggle-menu', 'ff6_player_toggle_overlay');
    bind('btn-toggle-opening', 'ff6_player_toggle_opening');
});

EM_JS(void, js_publish_player_stats,
      (int frames, int emuFrames, double fps, double avgFrameMs,
       int hd2d, int overlay, int opening, int romLoaded,
       const char* sceneMode, double bgCreates, double pipeCreates, int wgpuErrors), {
    window.__ff6PlayerStats = {
        frames: frames,
        emuFrames: emuFrames,
        fps: fps,
        avgFrameMs: avgFrameMs,
        hd2d: !!hd2d,
        overlay: !!overlay,
        opening: !!opening,
        romLoaded: !!romLoaded,
        sceneMode: UTF8ToString(sceneMode),
        bindGroupCreates: bgCreates,
        pipelineCreates: pipeCreates,
        wgpuErrors: wgpuErrors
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

struct PlayerState {
    gfx_wgpu::Context ctx;
    emu::Emulator emu;
    emu::FrameSnapshot snap;
    std::vector<int16_t> audioBuf;
    ff6::FieldTileDatabase tileDb;
    ff6::FieldGeometryBuilder geoBuilder;
    ff6::FieldMesh fieldMesh;
    ff6::WorldLutData worldLut;
    render::SnesGpuState snesGpu;
    render::Flat2DRenderer flat2d;
    render::FieldRenderer fieldRenderer;
    render::WorldRenderer worldRenderer;
    render::BattleRenderer battleRenderer;
    render::PostPipeline post;
    render::OpeningRenderer opening;
    render::UiOverlayRenderer uiOverlay;
    gfx_wgpu::Texture overlaySrcTex;
    platform::AudioSink audio;
    platform::FontAtlas font;
    platform::TextRenderer text;
    platform::WebAppLoop loop;
    wgpu::TextureFormat surfaceFormat = wgpu::TextureFormat::BGRA8Unorm;
    std::string romStem = "ff6";
    double frameAccum = 0.0;
    float worldTime = 0.0f;
    float openingTime = 3.8f;
    uint64_t lastWorldSig = 0;
    uint32_t sramSaveCounter = 0;
    bool hd2dEnabled = true;
    bool showOverlay = false;
    bool openingShowcase = false;
    uint64_t totalFrames = 0;
    uint64_t emuFrames = 0;
    double smoothedDt = 1.0 / 60.0;
    std::string lastSceneMode = "Idle";
};

PlayerState gPlayer;

void updateModeStatus() {
    if (!gPlayer.emu.isLoaded()) return;
    platform::showNotification(
        gPlayer.hd2dEnabled ? "HD-2D (F2)" : "Flat 2D (F2)",
        gPlayer.emu.romTitle());
}

void saveStateSlot0() {
    if (!gPlayer.emu.isLoaded()) {
        platform::showNotification("Save State", "Load a ROM first", true);
        return;
    }
    auto st = gPlayer.emu.saveState();
    if (st.empty()) {
        platform::showNotification("Save State", "Failed capturing state", true);
        return;
    }
    const std::string path = platform::saveStatePath(gPlayer.romStem, 0);
    if (!platform::writeFileBytes(path, st.data(), st.size())) {
        platform::showNotification("Save State", "Failed writing slot 0", true);
        return;
    }
    platform::syncToDiskAsync();
    platform::showNotification("Save State", "Saved slot 0");
}

void loadStateSlot0() {
    if (!gPlayer.emu.isLoaded()) {
        platform::showNotification("Load State", "Load a ROM first", true);
        return;
    }
    std::vector<uint8_t> st;
    const std::string path = platform::saveStatePath(gPlayer.romStem, 0);
    if (!platform::readFileBytes(path, st) || st.empty()) {
        platform::showNotification("Load State", "No save state in slot 0", true);
        return;
    }
    if (!gPlayer.emu.loadState(st.data(), st.size())) {
        platform::showNotification("Load State", "Invalid state in slot 0", true);
        return;
    }
    platform::showNotification("Load State", "Loaded slot 0");
}

void toggleHd2d() {
    gPlayer.hd2dEnabled = !gPlayer.hd2dEnabled;
    if (gPlayer.emu.isLoaded()) {
        updateModeStatus();
    } else {
        platform::showNotification("Render Mode", gPlayer.hd2dEnabled ? "HD-2D (F2)" : "Flat 2D (F2)");
    }
}

void toggleOverlay() {
    gPlayer.showOverlay = !gPlayer.showOverlay;
    platform::showNotification("Menu Overlay", gPlayer.showOverlay ? "Shown (F3/Tab)" : "Hidden");
}

void toggleOpening() {
    gPlayer.openingShowcase = !gPlayer.openingShowcase;
    platform::showNotification("Opening Showcase", gPlayer.openingShowcase ? "Active (F4)" : "Off");
}

void handleKey(const SDL_KeyboardEvent& k) {
    const bool down = k.down;
    if (down && k.key == SDLK_F2) {
        toggleHd2d();
        return;
    }
    if (down && (k.key == SDLK_F3 || k.key == SDLK_TAB)) {
        toggleOverlay();
        return;
    }
    if (down && k.key == SDLK_F4) {
        toggleOpening();
        return;
    }
    if (down && k.key == SDLK_F5) {
        saveStateSlot0();
        return;
    }
    if (down && k.key == SDLK_F7) {
        loadStateSlot0();
        return;
    }
    switch (k.key) {
        case SDLK_Z: gPlayer.emu.setButton(emu::Button::B, down); break;
        case SDLK_A: gPlayer.emu.setButton(emu::Button::Y, down); break;
        case SDLK_RSHIFT: gPlayer.emu.setButton(emu::Button::Select, down); break;
        case SDLK_RETURN: gPlayer.emu.setButton(emu::Button::Start, down); break;
        case SDLK_UP: gPlayer.emu.setButton(emu::Button::Up, down); break;
        case SDLK_DOWN: gPlayer.emu.setButton(emu::Button::Down, down); break;
        case SDLK_LEFT: gPlayer.emu.setButton(emu::Button::Left, down); break;
        case SDLK_RIGHT: gPlayer.emu.setButton(emu::Button::Right, down); break;
        case SDLK_X: gPlayer.emu.setButton(emu::Button::A, down); break;
        case SDLK_S: gPlayer.emu.setButton(emu::Button::X, down); break;
        case SDLK_D: gPlayer.emu.setButton(emu::Button::L, down); break;
        case SDLK_C: gPlayer.emu.setButton(emu::Button::R, down); break;
        default: break;
    }
}

std::string stripExt(const std::string& name) {
    const auto dot = name.find_last_of('.');
    return (dot == std::string::npos) ? name : name.substr(0, dot);
}

void saveSramToIdbfs() {
    if (!gPlayer.emu.isLoaded()) return;
    auto bat = gPlayer.emu.saveBattery();
    if (!bat.empty()) {
        platform::writeFileBytes(platform::sramPath(gPlayer.romStem), bat.data(), bat.size());
        platform::syncToDiskAsync();
    }
}

void loadRomBytes(const std::string& name, const std::vector<uint8_t>& bytes) {
    if (!gPlayer.emu.loadRom(bytes.data(), bytes.size())) {
        platform::showNotification("ROM Error", "LakeSnes rejected " + name, true);
        return;
    }
    gPlayer.romStem = stripExt(name);
    std::vector<uint8_t> sram;
    if (platform::readFileBytes(platform::sramPath(gPlayer.romStem), sram) && !sram.empty()) {
        gPlayer.emu.loadBattery(sram.data(), sram.size());
    }
    updateModeStatus();
}

void onFrame(double dt, uint64_t /*frameIndex*/) {
    auto dev = gPlayer.ctx.device();
    auto q = gPlayer.ctx.queue();

    ++gPlayer.totalFrames;
    const double clampedDt = std::clamp(dt, 0.001, 0.25);
    gPlayer.smoothedDt = gPlayer.smoothedDt * 0.9 + clampedDt * 0.1;

    if (gPlayer.emu.isLoaded()) {
        gPlayer.frameAccum += dt;
        const double step = 1.0 / 60.0;
        int ran = 0;
        while (gPlayer.frameAccum >= step && ran < 2) {
            gPlayer.emu.runFrame(gPlayer.snap, gPlayer.audioBuf);
            if (!gPlayer.audioBuf.empty()) {
                gPlayer.audio.pushSamples(gPlayer.audioBuf.data(), gPlayer.audioBuf.size() / 2u);
            }
            gPlayer.frameAccum -= step;
            ++ran;
            ++gPlayer.emuFrames;
            if (++gPlayer.sramSaveCounter >= 300u) {
                gPlayer.sramSaveCounter = 0u;
                saveSramToIdbfs();
            }
        }
        if (ran > 0) {
            gPlayer.snesGpu.upload(q, gPlayer.snap);
        }
    }

    wgpu::TextureView view = gPlayer.ctx.acquireSurfaceView();
    if (!view) return;

    gPlayer.worldTime += static_cast<float>(dt);
    gPlayer.openingTime += static_cast<float>(dt);
    auto enc = gPlayer.ctx.createEncoder("player_frame");

    const bool useOverlay = gPlayer.showOverlay && gPlayer.uiOverlay.isReady() && gPlayer.overlaySrcTex.handle();
    const wgpu::TextureView sceneDst = useOverlay ? gPlayer.overlaySrcTex.defaultView() : view;
    const wgpu::TextureFormat sceneFmt = useOverlay ? wgpu::TextureFormat::RGBA8Unorm : gPlayer.surfaceFormat;

    if (gPlayer.openingShowcase && gPlayer.opening.isReady() && gPlayer.post.isReady()) {
        gPlayer.lastSceneMode = "Opening";
        render::OpeningParams op{};
        op.time = gPlayer.openingTime;
        op.reveal = 0.2f;
        op.scroll = std::fmod(gPlayer.openingTime * 8.0f, 380.0f);
        op.triggerBolts = true;
        render::PostParams pp{};
        pp.exposure = 1.25f;
        pp.bloomThreshold = 0.55f;
        pp.bloomStrength = 0.45f;
        pp.lutStrength = 0.65f;
        pp.useCinemaLut = true;
        pp.vignette = 0.30f;
        gPlayer.opening.renderToHdr(dev, q, enc, op);
        gPlayer.post.render(dev, q, enc, gPlayer.opening.hdrColorView(), sceneDst, sceneFmt, pp);
    } else if (gPlayer.emu.isLoaded()) {
        const ff6::FieldMapState mapState = ff6::extractFieldMapState(gPlayer.snap);
        if (gPlayer.hd2dEnabled && gPlayer.worldRenderer.isReady() &&
            mapState.mode == ff6::SceneMode::World) {
            gPlayer.lastSceneMode = "World";
            const ff6::WorldMapState ws = ff6::extractWorldMapState(gPlayer.snap, mapState);
            if (ws.mapSignature != gPlayer.lastWorldSig) {
                ff6::buildWorldLut(gPlayer.snap, gPlayer.worldLut);
                gPlayer.worldRenderer.rebuildHeightfield(dev, q, enc, gPlayer.snesGpu, gPlayer.worldLut);
                gPlayer.lastWorldSig = ws.mapSignature;
            }
            render::WorldRenderParams wp{};
            wp.camera = render::WorldRenderer::buildWorldCamera(
                ws.worldX, 6.0f, ws.worldZ, ws.yawRad, ws.vehicle, ws.altitude, kOutW, kOutH);
            wp.time = gPlayer.worldTime;
            wp.ruinWorld = (ws.worldId == 1u);
            wp.objTileBase1 = mapState.objTileBase1;
            const float airY = (ws.vehicle == ff6::WorldVehicle::Airship) ? std::max(ws.altitude * 0.45f, 16.0f) : 0.0f;
            wp.blobs.push_back({ws.worldX, ws.worldZ,
                                ws.vehicle == ff6::WorldVehicle::Airship ? 18.0f : 10.0f,
                                ws.vehicle == ff6::WorldVehicle::Airship ? 14.0f : 8.0f,
                                0.55f, 3.0f,
                                ws.vehicle == ff6::WorldVehicle::Airship ? 1.0f : 0.0f,
                                ws.yawRad});
            for (const auto& sp : mapState.sprites) {
                const float dx = static_cast<float>(sp.screenX) - 120.0f;
                const float dz = static_cast<float>(sp.screenY) - 104.0f;
                if (dx * dx + dz * dz > 160.0f * 160.0f) continue;
                wp.sprites.push_back({ws.worldX + dx * 0.5f, ws.worldZ + dz * 0.5f, airY,
                                      sp.large ? 16.0f : 8.0f, sp.tile, sp.palette,
                                      sp.hflip, sp.vflip, sp.large});
            }
            gPlayer.worldRenderer.render(
                dev, q, enc, gPlayer.snesGpu, wp, sceneDst, sceneFmt, kOutW, kOutH);
        } else if (gPlayer.hd2dEnabled && gPlayer.battleRenderer.isReady() &&
                   mapState.mode == ff6::SceneMode::Battle) {
            gPlayer.lastSceneMode = "Battle";
            const ff6::BattleSceneState bs = ff6::extractBattleState(gPlayer.snap, mapState);
            render::BattleRenderParams bp{};
            bp.camera = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
            bp.time = gPlayer.worldTime;
            bp.shafts.push_back({{-75.0f, 120.0f, -68.0f}, {-25.0f, 0.0f, 20.0f}, {0.18f, 0.24f, 0.42f}});
            gPlayer.battleRenderer.render(
                dev, q, enc, gPlayer.snesGpu, bs, bp, sceneDst, sceneFmt, kOutW, kOutH);
        } else if (gPlayer.hd2dEnabled && gPlayer.fieldRenderer.isReady() &&
                   mapState.mode == ff6::SceneMode::Field) {
            gPlayer.lastSceneMode = "Field";
            gPlayer.geoBuilder.build(gPlayer.snap, mapState, gPlayer.tileDb, gPlayer.fieldMesh);
            render::FieldRenderParams fp{};
            fp.camera = render::FieldRenderer::buildObliqueCamera(
                gPlayer.fieldMesh.focusWorld[0],
                gPlayer.fieldMesh.focusWorld[1],
                gPlayer.fieldMesh.focusWorld[2],
                kOutW, kOutH);
            fp.charBase1 = mapState.charBase1;
            fp.charBase2 = mapState.charBase2;
            fp.objTileBase1 = mapState.objTileBase1;
            fp.clip1X = mapState.bg1ClipX;
            fp.clip1Y = mapState.bg1ClipY;
            fp.clip2X = mapState.bg2ClipX;
            fp.clip2Y = mapState.bg2ClipY;
            gPlayer.fieldRenderer.render(
                dev, q, enc, gPlayer.snesGpu, gPlayer.fieldMesh, fp,
                sceneDst, sceneFmt, kOutW, kOutH);
        } else {
            gPlayer.lastSceneMode = "Flat2D";
            gPlayer.flat2d.renderToTarget(
                dev, q, enc, gPlayer.snesGpu, sceneDst, sceneFmt, kOutW, kOutH, 2.0f);
        }
    } else {
        gPlayer.lastSceneMode = "Idle";
        wgpu::RenderPassColorAttachment ca{};
        ca.view = sceneDst;
        ca.loadOp = wgpu::LoadOp::Clear;
        ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.06, 0.08, 0.12, 1.0};
        wgpu::RenderPassDescriptor rpd{};
        rpd.colorAttachmentCount = 1;
        rpd.colorAttachments = &ca;
        auto pass = enc.BeginRenderPass(&rpd);
        if (gPlayer.text.isReady()) {
            const float white[4] = {0.92f, 0.95f, 1.0f, 1.0f};
            const float muted[4] = {0.58f, 0.67f, 0.80f, 1.0f};
            gPlayer.text.drawUtf8(dev, q, pass, "ff6hd WebGPU Player", 24.0f, 160.0f, 2.0f, kOutW, kOutH, white);
            gPlayer.text.drawUtf8(dev, q, pass, "Open ROM (.sfc) — F2: HD-2D | F3/Tab: Menu | F4: Opening | F5/F7: State", 24.0f, 200.0f, 1.0f, kOutW, kOutH, muted);
        }
        pass.End();
    }

    const double fps = 1.0 / gPlayer.smoothedDt;
    if (useOverlay) {
        char statusLine[96];
        std::snprintf(statusLine, sizeof(statusLine), "Mode: %s | %.1f FPS | F5/F7 State",
                      gPlayer.hd2dEnabled ? "HD-2D" : "Flat 2D", fps);
        gPlayer.uiOverlay.beginBatch();
        gPlayer.uiOverlay.addRoundedRect(64.0f, 152.0f, 384.0f, 156.0f, 14.0f, 0.72f, 0.80f, 0.96f, 0.90f);
        gPlayer.uiOverlay.addRoundedRect(67.0f, 155.0f, 378.0f, 150.0f, 12.0f, 0.08f, 0.13f, 0.28f, 0.92f);
        gPlayer.uiOverlay.addTextUtf8("FF6 HD-2D WebGPU", 92.0f, 172.0f, 2.0f, 1.0f, 0.96f, 0.82f, 1.0f);
        gPlayer.uiOverlay.addTextUtf8("\xe3\x83\x95\xe3\x82\xa1\xe3\x82\xa4\xe3\x83\x8a\xe3\x83\xab\xe3\x83\x95\xe3\x82\xa1\xe3\x83\xb3\xe3\x82\xbf\xe3\x82\xb8\xe3\x83\xbcVI",
                                      92.0f, 206.0f, 1.5f, 0.86f, 0.93f, 1.0f, 1.0f);
        gPlayer.uiOverlay.addTextUtf8(statusLine, 92.0f, 240.0f, 1.0f, 0.56f, 0.92f, 0.76f, 1.0f);
        gPlayer.uiOverlay.addTextUtf8("F2: HD-2D/2D  F3/Tab: Menu  F4: Opening", 92.0f, 268.0f, 1.0f, 0.70f, 0.80f, 0.96f, 1.0f);
        gPlayer.uiOverlay.render(dev, q, enc, gPlayer.overlaySrcTex.defaultView(),
                                 view, gPlayer.surfaceFormat, 0.72f, 0.55f);
    }

    gPlayer.ctx.submit(enc);

#ifdef __EMSCRIPTEN__
    const uint64_t bgTotal =
        gPlayer.flat2d.bindGroupCreateCount() +
        gPlayer.fieldRenderer.bindGroupCreateCount() +
        gPlayer.worldRenderer.bindGroupCreateCount() +
        gPlayer.battleRenderer.bindGroupCreateCount() +
        gPlayer.post.bindGroupCreateCount() +
        gPlayer.uiOverlay.bindGroupCreateCount() +
        gPlayer.opening.bindGroupCreateCount();
    const uint64_t pipeTotal =
        gPlayer.flat2d.pipelineCreateCount() +
        gPlayer.fieldRenderer.pipelineCreateCount() +
        gPlayer.worldRenderer.pipelineCreateCount() +
        gPlayer.battleRenderer.pipelineCreateCount() +
        gPlayer.post.pipelineCreateCount() +
        gPlayer.uiOverlay.pipelineCreateCount() +
        gPlayer.opening.pipelineCreateCount();
    js_publish_player_stats(
        static_cast<int>(gPlayer.totalFrames),
        static_cast<int>(gPlayer.emuFrames),
        fps,
        gPlayer.smoothedDt * 1000.0,
        gPlayer.hd2dEnabled ? 1 : 0,
        gPlayer.showOverlay ? 1 : 0,
        gPlayer.openingShowcase ? 1 : 0,
        gPlayer.emu.isLoaded() ? 1 : 0,
        gPlayer.lastSceneMode.c_str(),
        static_cast<double>(bgTotal),
        static_cast<double>(pipeTotal),
        static_cast<int>(gPlayer.ctx.uncapturedErrorCount()));
#endif
}

}  // namespace

#ifdef __EMSCRIPTEN__
extern "C" {

EMSCRIPTEN_KEEPALIVE void ff6_player_open_rom() {
    platform::showOpenFileDialog(
        ".sfc,.smc", platform::romCacheDir(),
        [](bool ok, const platform::PickedFile& file) {
            if (!ok || file.bytes.empty()) return;
            loadRomBytes(file.name, file.bytes);
            platform::syncToDiskAsync();
        });
}

EMSCRIPTEN_KEEPALIVE void ff6_player_export_save() {
    if (!gPlayer.emu.isLoaded()) {
        platform::showNotification("Save Export", "Load a ROM first", true);
        return;
    }
    auto bat = gPlayer.emu.saveBattery();
    if (bat.empty()) {
        platform::showNotification("Save Export", "No SRAM data yet");
        return;
    }
    platform::showSaveFileDialog(gPlayer.romStem + ".srm", bat.data(), bat.size());
    platform::showNotification("Save Export", "Downloaded " + gPlayer.romStem + ".srm");
}

EMSCRIPTEN_KEEPALIVE void ff6_player_toggle_mute() {
    const bool muted = !gPlayer.audio.isMuted();
    gPlayer.audio.setMuted(muted);
    platform::showNotification("Audio", muted ? "Muted" : "Unmuted");
}

EMSCRIPTEN_KEEPALIVE void ff6_player_save_state() {
    saveStateSlot0();
}

EMSCRIPTEN_KEEPALIVE void ff6_player_load_state() {
    loadStateSlot0();
}

EMSCRIPTEN_KEEPALIVE void ff6_player_toggle_hd2d() {
    toggleHd2d();
}

EMSCRIPTEN_KEEPALIVE void ff6_player_toggle_overlay() {
    toggleOverlay();
}

EMSCRIPTEN_KEEPALIVE void ff6_player_toggle_opening() {
    toggleOpening();
}

EMSCRIPTEN_KEEPALIVE void ff6_player_load_rom_bytes(const uint8_t* data, int len, const char* name) {
    if (!data || len <= 0) {
        platform::showNotification("ROM Error", "Empty ROM buffer", true);
        return;
    }
    std::vector<uint8_t> bytes(data, data + len);
    const std::string romName = (name && name[0]) ? std::string(name) : std::string("dropped.sfc");
    loadRomBytes(romName, bytes);
    platform::syncToDiskAsync();
}

}  // extern "C"
#endif

int main() {
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_AUDIO)) {
        std::fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }

    platform::showNotification("ff6hd", "Initializing WebGPU, TSV database & IDBFS...");
    gPlayer.emu.init();
    gPlayer.audio.init(48000, 2);
    gPlayer.tileDb.loadFromDirectory("/game");

#ifdef __EMSCRIPTEN__
    js_bind_player_buttons();
#endif

    platform::initStorageAsync([](bool /*storageOk*/) {
        gPlayer.ctx.initAsync("#canvas", [](bool ok, const std::string& err) {
            if (!ok) {
                platform::showNotification("WebGPU Error", err, true);
                return;
            }
            gPlayer.surfaceFormat = gPlayer.ctx.configureSurface(kOutW, kOutH);
            auto dev = gPlayer.ctx.device();
            auto q = gPlayer.ctx.queue();

            gPlayer.snesGpu.init(dev);

            const std::string vs = readTextFile("/wgsl/common_fullscreen.vert.wgsl");
            const std::string fs = readTextFile("/wgsl/flat2d.frag.wgsl");
            const std::string cs = readTextFile("/wgsl/aa_native.comp.wgsl");
            if (!gPlayer.flat2d.init(dev, vs.c_str(), fs.c_str(), cs.c_str(), gPlayer.surfaceFormat)) {
                platform::showNotification("Shader Error", "Failed initializing Flat2DRenderer", true);
                return;
            }

            const std::string blobVs = readTextFile("/wgsl/field_blob.vert.wgsl");
            const std::string blobFs = readTextFile("/wgsl/field_blob.frag.wgsl");
            gPlayer.fieldRenderer.init(dev, blobVs.c_str(), blobFs.c_str(), kOutW, kOutH, gPlayer.surfaceFormat);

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
            gPlayer.worldRenderer.init(dev, ws, kOutW, kOutH, gPlayer.surfaceFormat);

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
            gPlayer.battleRenderer.init(dev, bs, kOutW, kOutH, gPlayer.surfaceFormat);

            std::vector<uint8_t> ttf;
            if (platform::readFileBytes("/assets/fonts/ui-japanese.ttf", ttf) &&
                gPlayer.font.buildFromMemory(ttf.data(), ttf.size(), 12u, 1024u)) {
                gPlayer.text.init(dev, q, gPlayer.font, gPlayer.surfaceFormat);
            }

            const std::string pDown  = readTextFile("/wgsl/post_bloom_down.frag.wgsl");
            const std::string pUp    = readTextFile("/wgsl/post_bloom_up.frag.wgsl");
            const std::string pFinal = readTextFile("/wgsl/post_final.frag.wgsl");
            gPlayer.post.init(dev, pDown.c_str(), pUp.c_str(), pFinal.c_str(),
                              kOutW, kOutH, gPlayer.surfaceFormat);

            std::vector<uint8_t> sdfPng;
            render::DecodedGrayPng sdf;
            if (platform::readFileBytes("/assets/opening/title-sdf.png", sdfPng) &&
                render::decodeGrayscalePng(sdfPng.data(), sdfPng.size(), sdf)) {
                const std::string oClouds = readTextFile("/wgsl/opening_storm_clouds.frag.wgsl");
                const std::string oBolts  = readTextFile("/wgsl/opening_storm_bolts.frag.wgsl");
                const std::string oTitle  = readTextFile("/wgsl/opening_title_logo.frag.wgsl");
                render::OpeningShaderSources os{};
                os.fullscreenVert  = vs.c_str();
                os.stormCloudsFrag = oClouds.c_str();
                os.stormBoltsFrag  = oBolts.c_str();
                os.titleLogoFrag   = oTitle.c_str();
                gPlayer.opening.init(dev, q, os, sdf, kOutW, kOutH);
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
            if (gPlayer.uiOverlay.init(dev, q, us, kOutW, kOutH, gPlayer.surfaceFormat) &&
                gPlayer.font.glyphCount() > 0u) {
                gPlayer.uiOverlay.uploadFontAtlas(dev, q, gPlayer.font);
            }

            gPlayer.overlaySrcTex = gfx_wgpu::Texture::create(
                dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH,
                                           .format = gfx_wgpu::GlFormat::RGBA8,
                                           .renderAttachment = true, .sampled = true,
                                           .copySrc = false, .copyDst = false,
                                           .label = "player_overlay_src"});

            platform::showNotification("Ready", "Open ROM (.sfc) — F2: HD-2D | F3/Tab: Menu | F4: Opening | F5/F7: State");
            gPlayer.loop.attachAudio(&gPlayer.audio);
            gPlayer.loop.start(
                [](double dt, uint64_t fi) { onFrame(dt, fi); },
                [](const SDL_Event& ev) {
                    if (ev.type == SDL_EVENT_KEY_DOWN || ev.type == SDL_EVENT_KEY_UP) {
                        handleKey(ev.key);
                    }
                });
        });
    });

    return 0;
}

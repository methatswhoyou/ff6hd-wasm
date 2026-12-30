#include <SDL3/SDL.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#ifdef __EMSCRIPTEN_PTHREADS__
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#endif

#include "../emu/snes_emulator.hpp"
#include "../ff6/battle_state.hpp"
#include "../ff6/field_geometry.hpp"
#include "../ff6/field_tiles.hpp"
#include "../ff6/game_state.hpp"
#include "../ff6/world_state.hpp"
#include "../gfx_wgpu/wgpu_context.hpp"
#include "../gfx_wgpu/wgpu_passes.hpp"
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
       const char* sceneMode, double bgCreates, double pipeCreates, int wgpuErrors,
       int threaded, double emuThreadMs, int workerFrames), {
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
        wgpuErrors: wgpuErrors,
        threaded: !!threaded,
        crossOriginIsolated: !!window.crossOriginIsolated,
        emuThreadMs: emuThreadMs,
        workerFrames: workerFrames
    };
});

EM_JS(void, js_deliver_bug_capture_pixels, (const void* ptr, int byteLen, int w, int h), {
    if (typeof window.__ff6OnBugPixels === 'function') {
        const copy = (ptr && byteLen > 0) ? new Uint8Array(HEAPU8.buffer, ptr, byteLen).slice() : new Uint8Array(0);
        window.__ff6OnBugPixels(copy, w, h);
    }
});

EM_JS(void, js_deliver_bug_capture_state, (const void* ptr, int byteLen), {
    if (typeof window.__ff6OnBugState === 'function') {
        const copy = (ptr && byteLen > 0) ? new Uint8Array(HEAPU8.buffer, ptr, byteLen).slice() : new Uint8Array(0);
        window.__ff6OnBugState(copy);
    }
});

EM_JS(void, js_deliver_bug_capture_meta, (const char* jsonStr), {
    if (typeof window.__ff6OnBugMeta === 'function') {
        window.__ff6OnBugMeta(UTF8ToString(jsonStr));
    }
});

EM_JS(void, js_trigger_bug_report_ui, (), {
    if (typeof window.__ff6OpenBugReport === 'function') {
        window.__ff6OpenBugReport();
    }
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

#ifdef __EMSCRIPTEN_PTHREADS__
struct EmuPacket {
    emu::FrameSnapshot snap;
    ff6::FieldMapState mapState;
    ff6::FieldMesh fieldMesh;
    ff6::WorldMapState worldState;
    ff6::WorldLutData worldLut;
    bool worldLutDirty = false;
    ff6::BattleSceneState battleState;
    uint64_t frameId = 0;
};

struct MainEvent {
    enum class Kind {
        RomLoaded,
        SaveStateData,
        LoadStateResult,
        SaveSramData,
        BugReportState,
    };
    Kind kind = Kind::RomLoaded;
    bool ok = false;
    uint32_t crc32 = 0;
    std::string titleOrName;
    std::string path;
    bool download = false;
    std::vector<uint8_t> bytes;
};

struct WorkerCommand {
    enum class Kind {
        LoadRom,
        SaveState,
        LoadState,
        SaveSram,
        CaptureBugState,
    };
    Kind kind = Kind::LoadRom;
    std::string nameOrPath;
    bool download = false;
    std::vector<uint8_t> bytes;
    std::vector<uint8_t> extraBytes;
};

class EmuWorker {
public:
    ~EmuWorker() { stop(); }

    void start(const ff6::FieldTileDatabase* tileDb) {
        if (running_) return;
        tileDb_ = tileDb;
        for (int i = 0; i < 3; ++i) {
            slots_[i] = std::make_unique<EmuPacket>();
        }
        writeIdx_ = 0;
        readyIdx_ = 1;
        readIdx_ = 2;
        hasReady_ = false;
        readyWorldLutDirty_ = false;
        stop_.store(false, std::memory_order_release);
        running_ = true;
        thread_ = std::thread([this]() { runLoop(); });
    }

    void stop() {
        if (!running_) return;
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cmdMtx_);
        }
        cmdCv_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
        running_ = false;
    }

    void setButton(emu::Button btn, bool pressed) {
        const uint32_t bit = 1u << static_cast<int>(btn);
        if (pressed) {
            buttonMask_.fetch_or(bit, std::memory_order_relaxed);
        } else {
            buttonMask_.fetch_and(~bit, std::memory_order_relaxed);
        }
    }

    void setHd2dEnabled(bool enabled) {
        hd2dEnabled_.store(enabled, std::memory_order_relaxed);
    }

    void enqueueLoadRom(std::string name, std::vector<uint8_t> romBytes, std::vector<uint8_t> sramBytes) {
        pushCmd(WorkerCommand{WorkerCommand::Kind::LoadRom, std::move(name), false, std::move(romBytes), std::move(sramBytes)});
    }

    void enqueueSaveState(std::string path) {
        pushCmd(WorkerCommand{WorkerCommand::Kind::SaveState, std::move(path), false, {}, {}});
    }

    void enqueueLoadState(std::vector<uint8_t> stateBytes) {
        pushCmd(WorkerCommand{WorkerCommand::Kind::LoadState, {}, false, std::move(stateBytes), {}});
    }

    void enqueueSaveSram(std::string path, bool download) {
        pushCmd(WorkerCommand{WorkerCommand::Kind::SaveSram, std::move(path), download, {}, {}});
    }

    void enqueueCaptureBugState() {
        pushCmd(WorkerCommand{WorkerCommand::Kind::CaptureBugState, {}, false, {}, {}});
    }

    // Main-thread consumer: swaps in newest completed packet without copying FrameSnapshot.
    const EmuPacket* acquireLatestPacket(bool& outNewFrame, bool& outWorldLutDirty) {
        outNewFrame = false;
        outWorldLutDirty = false;
        {
            std::lock_guard<std::mutex> lk(slotMtx_);
            if (hasReady_) {
                std::swap(readIdx_, readyIdx_);
                hasReady_ = false;
                outNewFrame = true;
                outWorldLutDirty = readyWorldLutDirty_ || slots_[readIdx_]->worldLutDirty;
                readyWorldLutDirty_ = false;
                slots_[readIdx_]->worldLutDirty = false;
            }
        }
        return (slots_[readIdx_] && slots_[readIdx_]->frameId > 0) ? slots_[readIdx_].get() : nullptr;
    }

    void drainAudio(std::vector<int16_t>& outSamples) {
        outSamples.clear();
        std::lock_guard<std::mutex> lk(audioMtx_);
        if (!audioPending_.empty()) {
            outSamples.swap(audioPending_);
        }
    }

    void drainEvents(std::vector<MainEvent>& outEvents) {
        outEvents.clear();
        std::lock_guard<std::mutex> lk(evtMtx_);
        if (!pendingEvents_.empty()) {
            outEvents.swap(pendingEvents_);
        }
    }

    bool isRomLoaded() const { return romLoaded_.load(std::memory_order_acquire); }
    uint64_t workerFrames() const { return workerFrames_.load(std::memory_order_relaxed); }
    double emuThreadMs() const { return emuThreadMs_.load(std::memory_order_relaxed); }

private:
    void pushCmd(WorkerCommand cmd) {
        {
            std::lock_guard<std::mutex> lk(cmdMtx_);
            cmds_.push_back(std::move(cmd));
        }
        cmdCv_.notify_one();
    }

    void pushEvent(MainEvent ev) {
        std::lock_guard<std::mutex> lk(evtMtx_);
        pendingEvents_.push_back(std::move(ev));
    }

    void handleCommands(emu::Emulator& emu, std::string& activeRomStemPath, uint64_t& workerWorldSig, uint32_t& sramCounter) {
        std::deque<WorkerCommand> local;
        {
            std::lock_guard<std::mutex> lk(cmdMtx_);
            local.swap(cmds_);
        }
        while (!local.empty()) {
            WorkerCommand cmd = std::move(local.front());
            local.pop_front();
            switch (cmd.kind) {
                case WorkerCommand::Kind::LoadRom: {
                    const bool ok = emu.loadRom(cmd.bytes.data(), cmd.bytes.size());
                    if (ok) {
                        if (!cmd.extraBytes.empty()) {
                            emu.loadBattery(cmd.extraBytes.data(), cmd.extraBytes.size());
                        }
                        workerWorldSig = 0;
                        sramCounter = 0;
                        romLoaded_.store(true, std::memory_order_release);
                        const auto dot = cmd.nameOrPath.find_last_of('.');
                        const std::string stem = (dot == std::string::npos) ? cmd.nameOrPath : cmd.nameOrPath.substr(0, dot);
                        activeRomStemPath = platform::sramPath(stem);
                        pushEvent(MainEvent{MainEvent::Kind::RomLoaded, true, emu.romCrc32(), emu.romTitle(), cmd.nameOrPath, false, {}});
                    } else {
                        pushEvent(MainEvent{MainEvent::Kind::RomLoaded, false, 0u, {}, cmd.nameOrPath, false, {}});
                    }
                    break;
                }
                case WorkerCommand::Kind::SaveState: {
                    if (!emu.isLoaded()) {
                        pushEvent(MainEvent{MainEvent::Kind::SaveStateData, false, 0u, "Load a ROM first", cmd.nameOrPath, false, {}});
                        break;
                    }
                    auto st = emu.saveState();
                    pushEvent(MainEvent{MainEvent::Kind::SaveStateData, !st.empty(), 0u,
                                        st.empty() ? "Failed capturing state" : "Saved slot 0",
                                        cmd.nameOrPath, false, std::move(st)});
                    break;
                }
                case WorkerCommand::Kind::LoadState: {
                    if (!emu.isLoaded()) {
                        pushEvent(MainEvent{MainEvent::Kind::LoadStateResult, false, 0u, "Load a ROM first", {}, false, {}});
                        break;
                    }
                    const bool ok = emu.loadState(cmd.bytes.data(), cmd.bytes.size());
                    workerWorldSig = 0;
                    pushEvent(MainEvent{MainEvent::Kind::LoadStateResult, ok, 0u,
                                        ok ? "Loaded slot 0" : "Invalid state in slot 0", {}, false, {}});
                    break;
                }
                case WorkerCommand::Kind::SaveSram: {
                    if (!emu.isLoaded()) {
                        pushEvent(MainEvent{MainEvent::Kind::SaveSramData, false, 0u, "Load a ROM first", cmd.nameOrPath, cmd.download, {}});
                        break;
                    }
                    auto bat = emu.saveBattery();
                    pushEvent(MainEvent{MainEvent::Kind::SaveSramData, !bat.empty(), 0u,
                                        bat.empty() ? "No SRAM data yet" : "", cmd.nameOrPath, cmd.download, std::move(bat)});
                    break;
                }
                case WorkerCommand::Kind::CaptureBugState: {
                    if (!emu.isLoaded()) {
                        pushEvent(MainEvent{MainEvent::Kind::BugReportState, false, 0u, {}, {}, false, {}});
                        break;
                    }
                    auto st = emu.saveState();
                    pushEvent(MainEvent{MainEvent::Kind::BugReportState, !st.empty(), emu.romCrc32(),
                                        emu.romTitle(), {}, false, std::move(st)});
                    break;
                }
            }
        }
    }

    void runLoop() {
        using Clock = std::chrono::steady_clock;
        constexpr auto kFrameStep = std::chrono::nanoseconds(16666667);

        emu::Emulator emu;
        emu.init();
        std::vector<int16_t> audioBuf;
        ff6::FieldGeometryBuilder geoBuilder;
        std::string autoSramPath;
        uint64_t workerWorldSig = 0;
        uint32_t sramCounter = 0;
        uint64_t frameSeq = 0;
        double smoothedMs = 0.0;
        auto nextTick = Clock::now();

        while (!stop_.load(std::memory_order_acquire)) {
            handleCommands(emu, autoSramPath, workerWorldSig, sramCounter);

            if (!emu.isLoaded()) {
                std::unique_lock<std::mutex> lk(cmdMtx_);
                cmdCv_.wait(lk, [this]() {
                    return stop_.load(std::memory_order_acquire) || !cmds_.empty();
                });
                nextTick = Clock::now();
                continue;
            }

            const auto t0 = Clock::now();
            const uint32_t mask = buttonMask_.load(std::memory_order_relaxed);
            for (int b = 0; b < 12; ++b) {
                emu.setButton(static_cast<emu::Button>(b), (mask & (1u << b)) != 0u);
            }

            EmuPacket& pkt = *slots_[writeIdx_];
            emu.runFrame(pkt.snap, audioBuf);
            pkt.mapState = ff6::extractFieldMapState(pkt.snap);
            pkt.worldLutDirty = false;

            if (hd2dEnabled_.load(std::memory_order_relaxed)) {
                if (pkt.mapState.mode == ff6::SceneMode::World) {
                    pkt.worldState = ff6::extractWorldMapState(pkt.snap, pkt.mapState);
                    if (pkt.worldState.mapSignature != workerWorldSig) {
                        ff6::buildWorldLut(pkt.snap, pkt.worldLut);
                        workerWorldSig = pkt.worldState.mapSignature;
                        pkt.worldLutDirty = true;
                    }
                } else if (pkt.mapState.mode == ff6::SceneMode::Battle) {
                    pkt.battleState = ff6::extractBattleState(pkt.snap, pkt.mapState);
                } else if (pkt.mapState.mode == ff6::SceneMode::Field && tileDb_) {
                    geoBuilder.build(pkt.snap, pkt.mapState, *tileDb_, pkt.fieldMesh);
                }
            }

            pkt.frameId = ++frameSeq;

            if (!audioBuf.empty()) {
                std::lock_guard<std::mutex> alk(audioMtx_);
                constexpr size_t kMaxPending = 48000u * 2u / 5u; // ~200 ms stereo
                if (audioPending_.size() < kMaxPending) {
                    audioPending_.insert(audioPending_.end(), audioBuf.begin(), audioBuf.end());
                }
            }

            {
                std::lock_guard<std::mutex> slk(slotMtx_);
                const bool prevLutDirty = hasReady_ && (readyWorldLutDirty_ || slots_[readyIdx_]->worldLutDirty);
                std::swap(writeIdx_, readyIdx_);
                hasReady_ = true;
                readyWorldLutDirty_ = prevLutDirty || slots_[readyIdx_]->worldLutDirty;
            }

            workerFrames_.fetch_add(1u, std::memory_order_relaxed);
            if (++sramCounter >= 300u && !autoSramPath.empty()) {
                sramCounter = 0u;
                auto bat = emu.saveBattery();
                if (!bat.empty()) {
                    pushEvent(MainEvent{MainEvent::Kind::SaveSramData, true, 0u, "", autoSramPath, false, std::move(bat)});
                }
            }

            const auto t1 = Clock::now();
            const double stepMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
            smoothedMs = (smoothedMs == 0.0) ? stepMs : (smoothedMs * 0.9 + stepMs * 0.1);
            emuThreadMs_.store(smoothedMs, std::memory_order_relaxed);

            nextTick += kFrameStep;
            if (nextTick + std::chrono::milliseconds(50) < t1) {
                nextTick = t1 + kFrameStep;
            }
            if (nextTick > t1) {
                std::unique_lock<std::mutex> lk(cmdMtx_);
                cmdCv_.wait_until(lk, nextTick, [this]() {
                    return stop_.load(std::memory_order_acquire) || !cmds_.empty();
                });
            }
        }
    }

    const ff6::FieldTileDatabase* tileDb_ = nullptr;
    std::array<std::unique_ptr<EmuPacket>, 3> slots_{};
    int writeIdx_ = 0;
    int readyIdx_ = 1;
    int readIdx_ = 2;
    bool hasReady_ = false;
    bool readyWorldLutDirty_ = false;
    std::mutex slotMtx_;

    std::mutex audioMtx_;
    std::vector<int16_t> audioPending_;

    std::mutex evtMtx_;
    std::vector<MainEvent> pendingEvents_;

    std::mutex cmdMtx_;
    std::condition_variable cmdCv_;
    std::deque<WorkerCommand> cmds_;

    std::atomic<uint32_t> buttonMask_{0};
    std::atomic<bool> hd2dEnabled_{true};
    std::atomic<bool> stop_{false};
    std::atomic<bool> romLoaded_{false};
    std::atomic<uint64_t> workerFrames_{0};
    std::atomic<double> emuThreadMs_{0.0};
    std::thread thread_;
    bool running_ = false;
};
#endif

struct PlayerState {
    gfx_wgpu::Context ctx;
#ifdef __EMSCRIPTEN_PTHREADS__
    EmuWorker worker;
    std::vector<int16_t> workerAudioScratch;
    std::vector<MainEvent> workerEventScratch;
    const EmuPacket* activePacket = nullptr;
    std::string cachedRomTitle;
    uint32_t cachedRomCrc32 = 0;
#else
    emu::Emulator emu;
    emu::FrameSnapshot snap;
    std::vector<int16_t> audioBuf;
    ff6::FieldGeometryBuilder geoBuilder;
    ff6::FieldMesh fieldMesh;
    ff6::WorldLutData worldLut;
#endif
    ff6::FieldTileDatabase tileDb;
    render::SnesGpuState snesGpu;
    render::Flat2DRenderer flat2d;
    render::FieldRenderer fieldRenderer;
    render::WorldRenderer worldRenderer;
    render::BattleRenderer battleRenderer;
    render::PostPipeline post;
    render::OpeningRenderer opening;
    render::UiOverlayRenderer uiOverlay;
    gfx_wgpu::BlitHelper blitHelper;
    gfx_wgpu::Texture overlaySrcTex;
    gfx_wgpu::Texture captureTex;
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
    bool liveOpeningActive = false;
    bool liveOpeningSawStorm = false;
    float liveOpeningTime = 0.0f;
    bool bugCapturePending = false;
    uint64_t totalFrames = 0;
    uint64_t emuFrames = 0;
    double smoothedDt = 1.0 / 60.0;
    std::string lastSceneMode = "Idle";
};

PlayerState gPlayer;

bool isRomLoaded() {
#ifdef __EMSCRIPTEN_PTHREADS__
    return gPlayer.worker.isRomLoaded();
#else
    return gPlayer.emu.isLoaded();
#endif
}

std::string currentRomTitle() {
#ifdef __EMSCRIPTEN_PTHREADS__
    return gPlayer.cachedRomTitle;
#else
    return gPlayer.emu.romTitle();
#endif
}

uint32_t currentRomCrc32() {
#ifdef __EMSCRIPTEN_PTHREADS__
    return gPlayer.cachedRomCrc32;
#else
    return gPlayer.emu.romCrc32();
#endif
}

void updateModeStatus() {
    if (!isRomLoaded()) return;
    platform::showNotification(
        gPlayer.hd2dEnabled ? "HD-2D (F2)" : "Flat 2D (F2)",
        currentRomTitle());
}

void saveStateSlot0() {
    if (!isRomLoaded()) {
        platform::showNotification("Save State", "Load a ROM first", true);
        return;
    }
    const std::string path = platform::saveStatePath(gPlayer.romStem, 0);
#ifdef __EMSCRIPTEN_PTHREADS__
    gPlayer.worker.enqueueSaveState(path);
#else
    auto st = gPlayer.emu.saveState();
    if (st.empty()) {
        platform::showNotification("Save State", "Failed capturing state", true);
        return;
    }
    if (!platform::writeFileBytes(path, st.data(), st.size())) {
        platform::showNotification("Save State", "Failed writing slot 0", true);
        return;
    }
    platform::syncToDiskAsync();
    platform::showNotification("Save State", "Saved slot 0");
#endif
}

void loadStateSlot0() {
    if (!isRomLoaded()) {
        platform::showNotification("Load State", "Load a ROM first", true);
        return;
    }
    std::vector<uint8_t> st;
    const std::string path = platform::saveStatePath(gPlayer.romStem, 0);
    if (!platform::readFileBytes(path, st) || st.empty()) {
        platform::showNotification("Load State", "No save state in slot 0", true);
        return;
    }
#ifdef __EMSCRIPTEN_PTHREADS__
    gPlayer.worker.enqueueLoadState(std::move(st));
#else
    if (!gPlayer.emu.loadState(st.data(), st.size())) {
        platform::showNotification("Load State", "Invalid state in slot 0", true);
        return;
    }
    platform::showNotification("Load State", "Loaded slot 0");
#endif
}

void toggleHd2d() {
    gPlayer.hd2dEnabled = !gPlayer.hd2dEnabled;
#ifdef __EMSCRIPTEN_PTHREADS__
    gPlayer.worker.setHd2dEnabled(gPlayer.hd2dEnabled);
#endif
    if (isRomLoaded()) {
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

void setEmuButton(emu::Button btn, bool down) {
#ifdef __EMSCRIPTEN_PTHREADS__
    gPlayer.worker.setButton(btn, down);
#else
    gPlayer.emu.setButton(btn, down);
#endif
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
    if (down && k.key == SDLK_F8) {
#ifdef __EMSCRIPTEN__
        js_trigger_bug_report_ui();
#endif
        return;
    }
    switch (k.key) {
        case SDLK_Z: setEmuButton(emu::Button::B, down); break;
        case SDLK_A: setEmuButton(emu::Button::Y, down); break;
        case SDLK_RSHIFT: setEmuButton(emu::Button::Select, down); break;
        case SDLK_RETURN: setEmuButton(emu::Button::Start, down); break;
        case SDLK_UP: setEmuButton(emu::Button::Up, down); break;
        case SDLK_DOWN: setEmuButton(emu::Button::Down, down); break;
        case SDLK_LEFT: setEmuButton(emu::Button::Left, down); break;
        case SDLK_RIGHT: setEmuButton(emu::Button::Right, down); break;
        case SDLK_X: setEmuButton(emu::Button::A, down); break;
        case SDLK_S: setEmuButton(emu::Button::X, down); break;
        case SDLK_D: setEmuButton(emu::Button::L, down); break;
        case SDLK_C: setEmuButton(emu::Button::R, down); break;
        default: break;
    }
}

std::string stripExt(const std::string& name) {
    const auto dot = name.find_last_of('.');
    return (dot == std::string::npos) ? name : name.substr(0, dot);
}

#ifndef __EMSCRIPTEN_PTHREADS__
void saveSramToIdbfs() {
    if (!gPlayer.emu.isLoaded()) return;
    auto bat = gPlayer.emu.saveBattery();
    if (!bat.empty()) {
        platform::writeFileBytes(platform::sramPath(gPlayer.romStem), bat.data(), bat.size());
        platform::syncToDiskAsync();
    }
}
#endif

void loadRomBytes(const std::string& name, const std::vector<uint8_t>& bytes) {
    gPlayer.romStem = stripExt(name);
    std::vector<uint8_t> sram;
    platform::readFileBytes(platform::sramPath(gPlayer.romStem), sram);
#ifdef __EMSCRIPTEN_PTHREADS__
    gPlayer.worker.enqueueLoadRom(name, bytes, std::move(sram));
#else
    if (!gPlayer.emu.loadRom(bytes.data(), bytes.size())) {
        platform::showNotification("ROM Error", "LakeSnes rejected " + name, true);
        return;
    }
    if (!sram.empty()) {
        gPlayer.emu.loadBattery(sram.data(), sram.size());
    }
    updateModeStatus();
#endif
}

#ifdef __EMSCRIPTEN_PTHREADS__
void processWorkerEvents() {
    gPlayer.worker.drainEvents(gPlayer.workerEventScratch);
    for (const auto& ev : gPlayer.workerEventScratch) {
        switch (ev.kind) {
            case MainEvent::Kind::RomLoaded:
                if (ev.ok) {
                    gPlayer.cachedRomTitle = ev.titleOrName;
                    gPlayer.cachedRomCrc32 = ev.crc32;
                    updateModeStatus();
                } else {
                    platform::showNotification("ROM Error", "LakeSnes rejected " + ev.path, true);
                }
                break;
            case MainEvent::Kind::SaveStateData:
                if (!ev.ok || ev.bytes.empty()) {
                    platform::showNotification("Save State", ev.titleOrName, true);
                } else if (!platform::writeFileBytes(ev.path, ev.bytes.data(), ev.bytes.size())) {
                    platform::showNotification("Save State", "Failed writing slot 0", true);
                } else {
                    platform::syncToDiskAsync();
                    platform::showNotification("Save State", "Saved slot 0");
                }
                break;
            case MainEvent::Kind::LoadStateResult:
                platform::showNotification("Load State", ev.titleOrName, !ev.ok);
                break;
            case MainEvent::Kind::SaveSramData:
                if (ev.download) {
                    if (!ev.ok || ev.bytes.empty()) {
                        platform::showNotification("Save Export", ev.titleOrName, ev.titleOrName == "Load a ROM first");
                    } else {
                        platform::showSaveFileDialog(gPlayer.romStem + ".srm", ev.bytes.data(), ev.bytes.size());
                        platform::showNotification("Save Export", "Downloaded " + gPlayer.romStem + ".srm");
                    }
                } else if (ev.ok && !ev.bytes.empty() && !ev.path.empty()) {
                    platform::writeFileBytes(ev.path, ev.bytes.data(), ev.bytes.size());
                    platform::syncToDiskAsync();
                }
                break;
            case MainEvent::Kind::BugReportState:
#ifdef __EMSCRIPTEN__
                if (ev.ok && !ev.bytes.empty()) {
                    js_deliver_bug_capture_state(ev.bytes.data(), static_cast<int>(ev.bytes.size()));
                } else {
                    js_deliver_bug_capture_state(nullptr, 0);
                }
#endif
                break;
        }
    }
}
#endif

void onFrame(double dt, uint64_t /*frameIndex*/) {
    auto dev = gPlayer.ctx.device();
    auto q = gPlayer.ctx.queue();

    ++gPlayer.totalFrames;
    const double clampedDt = std::clamp(dt, 0.001, 0.25);
    gPlayer.smoothedDt = gPlayer.smoothedDt * 0.9 + clampedDt * 0.1;

#ifdef __EMSCRIPTEN_PTHREADS__
    processWorkerEvents();
    gPlayer.worker.drainAudio(gPlayer.workerAudioScratch);
    if (!gPlayer.workerAudioScratch.empty()) {
        gPlayer.audio.pushSamples(gPlayer.workerAudioScratch.data(),
                                  gPlayer.workerAudioScratch.size() / 2u);
    }
    bool newEmuFrame = false;
    bool newWorldLut = false;
    gPlayer.activePacket = gPlayer.worker.acquireLatestPacket(newEmuFrame, newWorldLut);
    gPlayer.emuFrames = gPlayer.worker.workerFrames();
    if (newEmuFrame && gPlayer.activePacket) {
        gPlayer.snesGpu.upload(q, gPlayer.activePacket->snap);
    }
#else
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
#endif

    wgpu::TextureView view = gPlayer.ctx.acquireSurfaceView();
    if (!view) return;

    gPlayer.worldTime += static_cast<float>(dt);
    gPlayer.openingTime += static_cast<float>(dt);
    auto enc = gPlayer.ctx.createEncoder("player_frame");

    const bool doBugCapture = gPlayer.bugCapturePending && gPlayer.captureTex.handle();
    if (doBugCapture) {
        gPlayer.bugCapturePending = false;
    }
    const wgpu::TextureView finalDst = doBugCapture ? gPlayer.captureTex.defaultView() : view;
    const wgpu::TextureFormat finalFmt = doBugCapture ? wgpu::TextureFormat::RGBA8Unorm : gPlayer.surfaceFormat;
    const bool useOverlay = gPlayer.showOverlay && gPlayer.uiOverlay.isReady() && gPlayer.overlaySrcTex.handle();
    const wgpu::TextureView sceneDst = useOverlay ? gPlayer.overlaySrcTex.defaultView() : finalDst;
    const wgpu::TextureFormat sceneFmt = useOverlay ? wgpu::TextureFormat::RGBA8Unorm : finalFmt;

    if (gPlayer.openingShowcase && gPlayer.opening.isReady() && gPlayer.post.isReady()) {
        gPlayer.lastSceneMode = "Opening";
        render::OpeningParams op{};
        op.time = gPlayer.openingTime;
        op.titleTime = 13.0f + std::fmod(gPlayer.openingTime, 12.0f);
        op.reveal = 10.5f;
        op.scroll = 512.0f + 12.0f * std::sin(gPlayer.openingTime * 0.25f);
        op.logoFade = 0.0f;
        op.triggerBolts = true;
        op.useWidescreenTitleAspect = true;
        render::PostParams pp{};
        pp.exposure = 1.15f;
        pp.bloomThreshold = 0.65f;
        pp.bloomStrength = 0.38f;
        pp.lutStrength = 0.65f;
        pp.useCinemaLut = true;
        pp.vignette = 0.30f;
        gPlayer.opening.renderToHdr(dev, q, enc, op);
        gPlayer.post.render(dev, q, enc, gPlayer.opening.hdrColorView(), sceneDst, sceneFmt, pp);
    } else if (
#ifdef __EMSCRIPTEN_PTHREADS__
        gPlayer.activePacket != nullptr
#else
        gPlayer.emu.isLoaded()
#endif
    ) {
#ifdef __EMSCRIPTEN_PTHREADS__
        const ff6::FieldMapState& mapState = gPlayer.activePacket->mapState;
#else
        const ff6::FieldMapState mapState = ff6::extractFieldMapState(gPlayer.snap);
#endif
        if (mapState.mode == ff6::SceneMode::Opening) {
            if (!gPlayer.liveOpeningActive) {
                gPlayer.liveOpeningActive = true;
                gPlayer.liveOpeningSawStorm = false;
                gPlayer.liveOpeningTime = 0.0f;
            }
            gPlayer.liveOpeningTime += static_cast<float>(dt);
        } else {
            gPlayer.liveOpeningActive = false;
            gPlayer.liveOpeningSawStorm = false;
            gPlayer.liveOpeningTime = 0.0f;
        }

        if (gPlayer.hd2dEnabled && gPlayer.opening.isReady() && gPlayer.post.isReady() &&
            mapState.mode == ff6::SceneMode::Opening) {
            gPlayer.lastSceneMode = "Opening";
            const float bri = std::clamp(static_cast<float>(mapState.brightness) / 15.0f, 0.0f, 1.0f);
            const int32_t s1x = mapState.scrollX1 & 0x3FF;
            const int32_t s1y = mapState.scrollY1 & 0x3FF;
            const int32_t s2x = mapState.scrollX2 & 0x3FF;
            const bool hasLogoSprites = (mapState.sprites.size() >= 10u);

            // Detect storm cloud scroll phase (task-2057: s1=(0, 11->280), s1=(256, 287->1023))
            if (s1y >= 8 && s1y <= 700) {
                gPlayer.liveOpeningSawStorm = true;
            }

            render::OpeningParams op{};
            op.time = gPlayer.openingTime;
            op.brightness = bri;
            op.useWidescreenTitleAspect = true;
            op.boltReaction = 1.0f;
            op.townFlash = 1.0f;

            if (!gPlayer.liveOpeningSawStorm && hasLogoSprites && s1x == 256 && s1y == 0) {
                // Early title card / copyright flash over dark storm clouds
                op.scroll = 140.0f;
                op.cloudFade = 0.35f * bri;
                op.logoFade = 0.0f;
                op.pan = 0.0f;
                op.titleTime = 5.5f + std::fmod(gPlayer.liveOpeningTime, 3.0f);
                op.reveal = 10.5f;
                op.triggerBolts = false;
            } else if (hasLogoSprites && s1x == 256 && s1y == 0 && gPlayer.liveOpeningSawStorm) {
                // Final held burning logo + "FINAL FANTASY III" title + lightning over Narshe ridge
                op.scroll = 512.0f;
                op.cloudFade = 1.0f;
                op.logoFade = 0.85f;
                op.pan = 1.0f;
                op.titleTime = 13.0f + std::fmod(gPlayer.openingTime, 12.0f);
                op.reveal = 10.5f;
                op.triggerBolts = true;
            } else if (s1x == 256 && s2x != 0) {
                // Pan / town silhouette reveal & lightning buildup
                const float revealT = std::clamp(static_cast<float>(s1y) / 320.0f, 0.0f, 1.0f);
                op.scroll = 420.0f + revealT * 116.0f;
                op.cloudFade = 1.0f;
                op.logoFade = revealT * 0.55f;
                op.pan = 0.6f + 0.4f * revealT;
                op.titleTime = 9.0f + revealT * 2.5f;
                op.reveal = 10.5f;
                op.triggerBolts = true;
            } else {
                // Storm cloud descent (s1y scrolls 11 -> 280) with volumetric lightning
                const float descent = std::clamp(static_cast<float>(s1y) / 280.0f, 0.0f, 1.0f);
                op.scroll = descent * 512.0f;
                op.cloudFade = 1.0f;
                op.logoFade = 0.0f;
                op.pan = 0.0f;
                op.titleTime = 0.0f;
                op.reveal = 10.5f;
                op.triggerBolts = true;
            }

            render::PostParams pp{};
            pp.exposure = 1.15f;
            pp.bloomThreshold = 0.65f;
            pp.bloomStrength = 0.38f;
            pp.lutStrength = 0.65f;
            pp.useCinemaLut = true;
            pp.vignette = 0.30f;
            gPlayer.opening.renderToHdr(dev, q, enc, op);
            gPlayer.post.render(dev, q, enc, gPlayer.opening.hdrColorView(), sceneDst, sceneFmt, pp);
        } else if (gPlayer.hd2dEnabled && gPlayer.worldRenderer.isReady() &&
                   mapState.mode == ff6::SceneMode::World) {
            gPlayer.lastSceneMode = "World";
#ifdef __EMSCRIPTEN_PTHREADS__
            const ff6::WorldMapState& ws = gPlayer.activePacket->worldState;
            if (newWorldLut || ws.mapSignature != gPlayer.lastWorldSig) {
                gPlayer.worldRenderer.rebuildHeightfield(dev, q, enc, gPlayer.snesGpu, gPlayer.activePacket->worldLut);
                gPlayer.lastWorldSig = ws.mapSignature;
            }
#else
            const ff6::WorldMapState ws = ff6::extractWorldMapState(gPlayer.snap, mapState);
            if (ws.mapSignature != gPlayer.lastWorldSig) {
                ff6::buildWorldLut(gPlayer.snap, gPlayer.worldLut);
                gPlayer.worldRenderer.rebuildHeightfield(dev, q, enc, gPlayer.snesGpu, gPlayer.worldLut);
                gPlayer.lastWorldSig = ws.mapSignature;
            }
#endif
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
#ifdef __EMSCRIPTEN_PTHREADS__
            const ff6::BattleSceneState& bs = gPlayer.activePacket->battleState;
#else
            const ff6::BattleSceneState bs = ff6::extractBattleState(gPlayer.snap, mapState);
#endif
            render::BattleRenderParams bp{};
            bp.camera = render::BattleRenderer::buildBattleCamera(kOutW, kOutH);
            bp.time = gPlayer.worldTime;
            bp.shafts.push_back({{-75.0f, 120.0f, -68.0f}, {-25.0f, 0.0f, 20.0f}, {0.18f, 0.24f, 0.42f}});
            gPlayer.battleRenderer.render(
                dev, q, enc, gPlayer.snesGpu, bs, bp, sceneDst, sceneFmt, kOutW, kOutH);
        } else if (gPlayer.hd2dEnabled && gPlayer.fieldRenderer.isReady() &&
                   mapState.mode == ff6::SceneMode::Field) {
            gPlayer.lastSceneMode = "Field";
#ifdef __EMSCRIPTEN_PTHREADS__
            const ff6::FieldMesh& fMesh = gPlayer.activePacket->fieldMesh;
#else
            gPlayer.geoBuilder.build(gPlayer.snap, mapState, gPlayer.tileDb, gPlayer.fieldMesh);
            const ff6::FieldMesh& fMesh = gPlayer.fieldMesh;
#endif
            render::FieldRenderParams fp{};
            fp.camera = render::FieldRenderer::buildObliqueCamera(
                fMesh.focusWorld[0],
                fMesh.focusWorld[1],
                fMesh.focusWorld[2],
                kOutW, kOutH);
            fp.charBase1 = mapState.charBase1;
            fp.charBase2 = mapState.charBase2;
            fp.objTileBase1 = mapState.objTileBase1;
            fp.clip1X = mapState.bg1ClipX;
            fp.clip1Y = mapState.bg1ClipY;
            fp.clip2X = mapState.bg2ClipX;
            fp.clip2Y = mapState.bg2ClipY;
            {
                const float bri = std::clamp(static_cast<float>(mapState.brightness) / 15.0f, 0.25f, 1.0f);
#ifdef __EMSCRIPTEN_PTHREADS__
                const uint16_t b0 = gPlayer.activePacket->snap.cgram[0];
#else
                const uint16_t b0 = gPlayer.snap.cgram[0];
#endif
                const float br = static_cast<float>(b0 & 31u) / 31.0f;
                const float bg = static_cast<float>((b0 >> 5u) & 31u) / 31.0f;
                const float bb = static_cast<float>((b0 >> 10u) & 31u) / 31.0f;
                fp.fogColor[0] = (0.04f + br * 0.14f) * bri;
                fp.fogColor[1] = (0.05f + bg * 0.14f) * bri;
                fp.fogColor[2] = (0.09f + bb * 0.18f) * bri;
                fp.ambientColor[0] = 0.32f + 0.12f * bri;
                fp.ambientColor[1] = 0.34f + 0.12f * bri;
                fp.ambientColor[2] = 0.42f + 0.14f * bri;
            }
            fp.lightCount = static_cast<uint32_t>(std::min<size_t>(fMesh.lights.size(), 8u));
            for (uint32_t li = 0; li < fp.lightCount; ++li) {
                const auto& l = fMesh.lights[li];
                fp.lightPosRadius[li][0] = l.x;
                fp.lightPosRadius[li][1] = l.y;
                fp.lightPosRadius[li][2] = l.z;
                fp.lightPosRadius[li][3] = l.radius;
                fp.lightColorIntensity[li][0] = l.r;
                fp.lightColorIntensity[li][1] = l.g;
                fp.lightColorIntensity[li][2] = l.b;
                fp.lightColorIntensity[li][3] = l.intensity;
            }
            gPlayer.fieldRenderer.render(
                dev, q, enc, gPlayer.snesGpu, fMesh, fp,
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
            gPlayer.text.drawUtf8(dev, q, pass, "ff6hd WebGPU Player", 24.0f, 160.0f, 2.0f, kOutW, kOutH, white, sceneFmt);
            gPlayer.text.drawUtf8(dev, q, pass, "Open ROM (.sfc) — F2: HD-2D | F3/Tab: Menu | F4: Opening | F5/F7: State", 24.0f, 200.0f, 1.0f, kOutW, kOutH, muted, sceneFmt);
        }
        pass.End();
    }

    const double fps = 1.0 / gPlayer.smoothedDt;
#ifdef __EMSCRIPTEN_PTHREADS__
    const bool isThreaded = true;
    const double emuThreadMs = gPlayer.worker.emuThreadMs();
    const uint64_t workerFrames = gPlayer.worker.workerFrames();
#else
    const bool isThreaded = false;
    const double emuThreadMs = 0.0;
    const uint64_t workerFrames = 0;
#endif
    if (useOverlay) {
        char statusLine[128];
        if (isThreaded) {
            std::snprintf(statusLine, sizeof(statusLine), "MT | %s | %.1f FPS | Emu %.1fms",
                          gPlayer.hd2dEnabled ? "HD-2D" : "Flat 2D", fps, emuThreadMs);
        } else {
            std::snprintf(statusLine, sizeof(statusLine), "Mode: %s | %.1f FPS | F5/F7 State",
                          gPlayer.hd2dEnabled ? "HD-2D" : "Flat 2D", fps);
        }
        gPlayer.uiOverlay.beginBatch();
        gPlayer.uiOverlay.addRoundedRect(64.0f, 152.0f, 384.0f, 156.0f, 14.0f, 0.72f, 0.80f, 0.96f, 0.90f);
        gPlayer.uiOverlay.addRoundedRect(67.0f, 155.0f, 378.0f, 150.0f, 12.0f, 0.08f, 0.13f, 0.28f, 0.92f);
        gPlayer.uiOverlay.addTextUtf8("FF6 HD-2D WebGPU", 92.0f, 172.0f, 2.0f, 1.0f, 0.96f, 0.82f, 1.0f);
        gPlayer.uiOverlay.addTextUtf8("\xe3\x83\x95\xe3\x82\xa1\xe3\x82\xa4\xe3\x83\x8a\xe3\x83\xab\xe3\x83\x95\xe3\x82\xa1\xe3\x83\xb3\xe3\x82\xbf\xe3\x82\xb8\xe3\x83\xbcVI",
                                      92.0f, 206.0f, 1.5f, 0.86f, 0.93f, 1.0f, 1.0f);
        gPlayer.uiOverlay.addTextUtf8(statusLine, 92.0f, 240.0f, 1.0f, 0.56f, 0.92f, 0.76f, 1.0f);
        gPlayer.uiOverlay.addTextUtf8("F2: HD-2D/2D  F3/Tab: Menu  F4: Opening", 92.0f, 268.0f, 1.0f, 0.70f, 0.80f, 0.96f, 1.0f);
        gPlayer.uiOverlay.render(dev, q, enc, gPlayer.overlaySrcTex.defaultView(),
                                 finalDst, finalFmt, 0.72f, 0.55f);
    }

    if (doBugCapture) {
        gPlayer.blitHelper.blit(dev, enc, gPlayer.captureTex.defaultView(), view, gPlayer.surfaceFormat, false);
#ifdef __EMSCRIPTEN__
        std::ostringstream js;
        const bool loaded = isRomLoaded();
        js << "{";
        js << "\"sceneMode\":\"" << gPlayer.lastSceneMode << "\"";
        js << ",\"romLoaded\":" << (loaded ? "true" : "false");
        std::string safeTitle;
        for (char ch : currentRomTitle()) {
            if (ch == '"' || ch == '\\') safeTitle.push_back('\\');
            if (ch >= 32 && ch < 127) safeTitle.push_back(ch);
        }
        char crcBuf[16];
        std::snprintf(crcBuf, sizeof(crcBuf), "%08X", currentRomCrc32());
        js << ",\"romTitle\":\"" << safeTitle << "\"";
        js << ",\"romCrc32\":\"" << crcBuf << "\"";
        js << ",\"frames\":" << gPlayer.totalFrames;
        js << ",\"emuFrames\":" << gPlayer.emuFrames;
        js << ",\"fps\":" << fps;
        js << ",\"avgFrameMs\":" << (gPlayer.smoothedDt * 1000.0);
        js << ",\"emuThreadMs\":" << emuThreadMs;
        js << ",\"hd2d\":" << (gPlayer.hd2dEnabled ? "true" : "false");
        js << ",\"overlay\":" << (gPlayer.showOverlay ? "true" : "false");
        js << ",\"openingShowcase\":" << (gPlayer.openingShowcase ? "true" : "false");
        js << ",\"threaded\":" << (isThreaded ? "true" : "false");
        js << ",\"wgpuErrors\":" << gPlayer.ctx.uncapturedErrorCount();
        auto jsonEscapeErr = [](const std::string& s) {
            std::string out;
            out.reserve(s.size());
            for (char ch : s) {
                if (ch == '"' || ch == '\\') out.push_back('\\');
                else if (ch == '\n' || ch == '\r') out.push_back(' ');
                else if (ch >= 32 && ch < 127) out.push_back(ch);
            }
            return out;
        };
        js << ",\"firstWgpuError\":\"" << jsonEscapeErr(gPlayer.ctx.firstError()) << "\"";
        js << ",\"lastWgpuError\":\"" << jsonEscapeErr(gPlayer.ctx.lastError()) << "\"";
        if (loaded) {
#ifdef __EMSCRIPTEN_PTHREADS__
            const emu::FrameSnapshot* snapPtr = gPlayer.activePacket ? &gPlayer.activePacket->snap : nullptr;
            const ff6::FieldMapState* msPtr = gPlayer.activePacket ? &gPlayer.activePacket->mapState : nullptr;
            const ff6::FieldMesh* fmPtr = gPlayer.activePacket ? &gPlayer.activePacket->fieldMesh : nullptr;
#else
            const emu::FrameSnapshot* snapPtr = &gPlayer.snap;
            const ff6::FieldMapState msLocal = ff6::extractFieldMapState(gPlayer.snap);
            const ff6::FieldMapState* msPtr = &msLocal;
            const ff6::FieldMesh* fmPtr = &gPlayer.fieldMesh;
#endif
            if (snapPtr && msPtr) {
                char hexBuf[16];
                std::snprintf(hexBuf, sizeof(hexBuf), "0x%03X", msPtr->mapId);
                js << ",\"mapId\":\"" << hexBuf << "\"";
                js << ",\"mapIdDec\":" << msPtr->mapId;
                js << ",\"ppuMode\":" << static_cast<int>(msPtr->ppuMode);
                js << ",\"brightness\":" << static_cast<int>(msPtr->brightness);
                js << ",\"forcedBlank\":" << (ff6::lineReg(*snapPtr, 112, 10) != 0 ? "true" : "false");
                js << ",\"scrollX1\":" << msPtr->scrollX1;
                js << ",\"scrollY1\":" << msPtr->scrollY1;
                js << ",\"scrollX2\":" << msPtr->scrollX2;
                js << ",\"scrollY2\":" << msPtr->scrollY2;
                js << ",\"scrollX3\":" << msPtr->scrollX3;
                js << ",\"scrollY3\":" << msPtr->scrollY3;
                std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", static_cast<unsigned>(ff6::lineReg(*snapPtr, 112, 11) & 0x7FFFu));
                js << ",\"bg1tm\":\"" << hexBuf << "\"";
                std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", static_cast<unsigned>(ff6::lineReg(*snapPtr, 112, 12) & 0x7FFFu));
                js << ",\"bg2tm\":\"" << hexBuf << "\"";
                std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", static_cast<unsigned>(ff6::lineReg(*snapPtr, 112, 13) & 0x7FFFu));
                js << ",\"bg3tm\":\"" << hexBuf << "\"";
                std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", static_cast<unsigned>(msPtr->charBase1));
                js << ",\"charBase1\":\"" << hexBuf << "\"";
                std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", static_cast<unsigned>(msPtr->charBase2));
                js << ",\"charBase2\":\"" << hexBuf << "\"";
                std::snprintf(hexBuf, sizeof(hexBuf), "0x%04X", static_cast<unsigned>(msPtr->objTileBase1));
                js << ",\"objTileBase1\":\"" << hexBuf << "\"";
                js << ",\"partyTileX\":" << static_cast<int>(msPtr->partyTileX);
                js << ",\"partyTileY\":" << static_cast<int>(msPtr->partyTileY);
                js << ",\"hasValidBg1\":" << (msPtr->hasValidBg1 ? "true" : "false");
                js << ",\"hasValidBg2\":" << (msPtr->hasValidBg2 ? "true" : "false");
                js << ",\"oamSprites\":" << msPtr->sprites.size();
                if (fmPtr) {
                    js << ",\"fieldFloorQuads\":" << fmPtr->floorQuads;
                    js << ",\"fieldExtrudedQuads\":" << fmPtr->extrudedQuads;
                    js << ",\"fieldSpriteCount\":" << fmPtr->spriteCount;
                    js << ",\"fieldLightCount\":" << fmPtr->lights.size();
                }
            }
        }
        js << "}";
        const std::string metaJson = js.str();
        js_deliver_bug_capture_meta(metaJson.c_str());

#ifdef __EMSCRIPTEN_PTHREADS__
        if (loaded) {
            gPlayer.worker.enqueueCaptureBugState();
        } else {
            js_deliver_bug_capture_state(nullptr, 0);
        }
#else
        if (loaded) {
            auto st = gPlayer.emu.saveState();
            js_deliver_bug_capture_state(st.empty() ? nullptr : st.data(), static_cast<int>(st.size()));
        } else {
            js_deliver_bug_capture_state(nullptr, 0);
        }
#endif
        gfx_wgpu::ReadbackPool::readTexture2D(
            dev, q, enc, gPlayer.captureTex, 0u, 0u,
            [](bool ok, const std::vector<uint8_t>& rgba) {
                if (ok && rgba.size() == static_cast<size_t>(kOutW * kOutH * 4u)) {
                    js_deliver_bug_capture_pixels(rgba.data(), static_cast<int>(rgba.size()),
                                                  static_cast<int>(kOutW), static_cast<int>(kOutH));
                } else {
                    std::fprintf(stderr, "[bugcap] pixel readback failed ok=%d bytes=%zu expected=%u\n",
                                 ok ? 1 : 0, rgba.size(), kOutW * kOutH * 4u);
                    js_deliver_bug_capture_pixels(nullptr, 0, static_cast<int>(kOutW), static_cast<int>(kOutH));
                }
            });
#else
        gPlayer.ctx.submit(enc);
#endif
    } else {
        gPlayer.ctx.submit(enc);
    }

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
        isRomLoaded() ? 1 : 0,
        gPlayer.lastSceneMode.c_str(),
        static_cast<double>(bgTotal),
        static_cast<double>(pipeTotal),
        static_cast<int>(gPlayer.ctx.uncapturedErrorCount()),
        isThreaded ? 1 : 0,
        emuThreadMs,
        static_cast<int>(workerFrames));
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
    if (!isRomLoaded()) {
        platform::showNotification("Save Export", "Load a ROM first", true);
        return;
    }
#ifdef __EMSCRIPTEN_PTHREADS__
    gPlayer.worker.enqueueSaveSram({}, true);
#else
    auto bat = gPlayer.emu.saveBattery();
    if (bat.empty()) {
        platform::showNotification("Save Export", "No SRAM data yet");
        return;
    }
    platform::showSaveFileDialog(gPlayer.romStem + ".srm", bat.data(), bat.size());
    platform::showNotification("Save Export", "Downloaded " + gPlayer.romStem + ".srm");
#endif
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

EMSCRIPTEN_KEEPALIVE void ff6_player_set_button(int btn, int pressed) {
    if (btn < 0 || btn > 11) return;
    setEmuButton(static_cast<emu::Button>(btn), pressed != 0);
}

EMSCRIPTEN_KEEPALIVE void ff6_player_request_bug_capture() {
    gPlayer.bugCapturePending = true;
}

EMSCRIPTEN_KEEPALIVE void ff6_player_load_state_bytes(const uint8_t* data, int len) {
    if (!isRomLoaded()) {
        platform::showNotification("Load State", "Load a ROM first", true);
        return;
    }
    if (!data || len <= 0) {
        platform::showNotification("Load State", "Empty state buffer", true);
        return;
    }
#ifdef __EMSCRIPTEN_PTHREADS__
    std::vector<uint8_t> st(data, data + len);
    gPlayer.worker.enqueueLoadState(std::move(st));
#else
    if (!gPlayer.emu.loadState(data, static_cast<size_t>(len))) {
        platform::showNotification("Load State", "Invalid state file", true);
        return;
    }
    platform::showNotification("Load State", "Loaded state file");
#endif
}

EMSCRIPTEN_KEEPALIVE void ff6_player_open_state() {
    if (!isRomLoaded()) {
        platform::showNotification("Load State", "Load a ROM first", true);
        return;
    }
    platform::showOpenFileDialog(
        ".state", platform::romCacheDir(),
        [](bool ok, const platform::PickedFile& file) {
            if (!ok || file.bytes.empty()) return;
#ifdef __EMSCRIPTEN_PTHREADS__
            gPlayer.worker.enqueueLoadState(file.bytes);
#else
            if (!gPlayer.emu.loadState(file.bytes.data(), file.bytes.size())) {
                platform::showNotification("Load State", "Invalid state file", true);
                return;
            }
            platform::showNotification("Load State", "Loaded " + file.name);
#endif
        });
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
    gPlayer.audio.init(48000, 2);
    gPlayer.tileDb.loadFromDirectory("/game");
#ifdef __EMSCRIPTEN_PTHREADS__
    gPlayer.worker.start(&gPlayer.tileDb);
#else
    gPlayer.emu.init();
#endif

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
            gPlayer.captureTex = gfx_wgpu::Texture::create(
                dev, gfx_wgpu::TextureDesc{.width = kOutW, .height = kOutH,
                                           .format = gfx_wgpu::GlFormat::RGBA8,
                                           .renderAttachment = true, .sampled = true,
                                           .copySrc = true, .copyDst = false,
                                           .label = "player_bug_capture"});
            gPlayer.blitHelper.init(dev);

#ifdef __EMSCRIPTEN_PTHREADS__
            platform::showNotification("Ready [MT]", "Open ROM (.sfc) — F2: HD-2D | F3/Tab: Menu | F4: Opening | F5/F7: State | F8: Report");
#else
            platform::showNotification("Ready", "Open ROM (.sfc) — F2: HD-2D | F3/Tab: Menu | F4: Opening | F5/F7: State | F8: Report");
#endif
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

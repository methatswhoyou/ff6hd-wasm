#include "web_app_loop.hpp"
#include "web_audio.hpp"

#include <algorithm>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

namespace platform {

void WebAppLoop::tickTrampoline(void* user) {
    if (user) {
        static_cast<WebAppLoop*>(user)->tick();
    }
}

void WebAppLoop::start(FrameCallback onFrame, EventCallback onEvent) {
    if (running_) {
        stop();
    }
    onFrame_ = std::move(onFrame);
    onEvent_ = std::move(onEvent);
    lastTicksNs_ = SDL_GetTicksNS();
    frameIndex_ = 0;
    running_ = true;

#ifdef __EMSCRIPTEN__
    emscripten_set_main_loop_arg(&WebAppLoop::tickTrampoline, this, 0, false);
#endif
}

void WebAppLoop::stop() {
    if (!running_) return;
    running_ = false;
#ifdef __EMSCRIPTEN__
    emscripten_cancel_main_loop();
#endif
}

void WebAppLoop::tick() {
    if (!running_) return;

    const uint64_t nowNs = SDL_GetTicksNS();
    double dt = 0.0;
    if (nowNs >= lastTicksNs_) {
        dt = static_cast<double>(nowNs - lastTicksNs_) * 1e-9;
    }
    lastTicksNs_ = nowNs;
    dt = std::clamp(dt, 0.0, 0.1);

    SDL_Event ev{};
    while (SDL_PollEvent(&ev)) {
        if (audio_ && (ev.type == SDL_EVENT_KEY_DOWN || ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN)) {
            audio_->unlockWebAudio();
        }
        if (onEvent_) {
            onEvent_(ev);
        }
    }

    if (onFrame_) {
        onFrame_(dt, frameIndex_++);
    }
}

}  // namespace platform

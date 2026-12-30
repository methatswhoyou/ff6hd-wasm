#pragma once

#include <SDL3/SDL.h>

#include <cstdint>
#include <functional>

namespace platform {

class AudioSink;

// Single-threaded Emscripten main loop harness replacing blocking desktop main/SDL_Delay loops.
class WebAppLoop {
public:
    using FrameCallback = std::function<void(double dtSeconds, uint64_t frameIndex)>;
    using EventCallback = std::function<void(const SDL_Event& ev)>;

    void attachAudio(AudioSink* audio) { audio_ = audio; }
    void start(FrameCallback onFrame, EventCallback onEvent = nullptr);
    void stop();
    bool isRunning() const { return running_; }
    uint64_t frameIndex() const { return frameIndex_; }

private:
    static void tickTrampoline(void* user);
    void tick();

    FrameCallback onFrame_;
    EventCallback onEvent_;
    AudioSink* audio_ = nullptr;
    uint64_t lastTicksNs_ = 0;
    uint64_t frameIndex_ = 0;
    bool running_ = false;
};

}  // namespace platform

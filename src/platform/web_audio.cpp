#include "web_audio.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>

EM_JS(void, js_install_audio_unlock, (), {
    if (window.__ff6AudioUnlockInstalled) return;
    window.__ff6AudioUnlockInstalled = true;
    const resume = () => {
        try {
            const ctx = Module.SDL3 && Module.SDL3.audioContext;
            if (ctx && ctx.state === 'suspended') {
                ctx.resume().catch(() => {});
            }
        } catch (_) {}
    };
    window.addEventListener('pointerdown', resume, { passive: true, once: true });
    window.addEventListener('keydown', resume, { passive: true, once: true });
});

EM_JS(void, js_unlock_web_audio, (), {
    try {
        const ctx = Module.SDL3 && Module.SDL3.audioContext;
        if (ctx && ctx.state === 'suspended') {
            ctx.resume().catch(() => {});
        }
    } catch (_) {}
});
#endif

namespace platform {

AudioSink::~AudioSink() {
    shutdown();
}

bool AudioSink::init(int sampleRate, int channels) {
    shutdown();

    sampleRate_ = sampleRate;
    channels_ = channels;
    // Cap buffered audio latency to ~200 ms (bytes = rate * channels * sizeof(int16_t) / 5)
    maxQueuedBytes_ = (sampleRate_ * channels_ * static_cast<int>(sizeof(int16_t))) / 5;

    if ((SDL_WasInit(SDL_INIT_AUDIO) & SDL_INIT_AUDIO) == 0) {
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
            std::fprintf(stderr, "[audio] SDL_InitSubSystem(SDL_INIT_AUDIO) failed: %s\n", SDL_GetError());
            return false;
        }
    }

    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_S16;
    spec.channels = channels_;
    spec.freq = sampleRate_;

    stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
    if (!stream_) {
        std::fprintf(stderr, "[audio] SDL_OpenAudioDeviceStream failed: %s\n", SDL_GetError());
        return false;
    }

    // Pre-fill 2400 stereo frames (9600 bytes = 0x2580, matching ff6hd @ 0x21ad00) of silence.
    const size_t prefillBytes = 2400u * static_cast<size_t>(channels_) * sizeof(int16_t);
    std::vector<uint8_t> silence(prefillBytes, 0);
    SDL_PutAudioStreamData(stream_, silence.data(), static_cast<int>(silence.size()));

    if (!SDL_ResumeAudioStreamDevice(stream_)) {
        std::fprintf(stderr, "[audio] SDL_ResumeAudioStreamDevice warning: %s\n", SDL_GetError());
    }

#ifdef __EMSCRIPTEN__
    js_install_audio_unlock();
#endif

    return true;
}

bool AudioSink::pushSamples(const int16_t* interleavedSamples, size_t frameCount) {
    if (!stream_ || !interleavedSamples || frameCount == 0) {
        return false;
    }
    if (muted_) {
        return true;
    }
    if (queuedBytes() > maxQueuedBytes_) {
        // Drop to keep latency bounded under single-threaded jitter.
        return true;
    }
    const int byteCount = static_cast<int>(frameCount * static_cast<size_t>(channels_) * sizeof(int16_t));
    return SDL_PutAudioStreamData(stream_, interleavedSamples, byteCount);
}

int AudioSink::queuedBytes() const {
    if (!stream_) return 0;
    const int q = SDL_GetAudioStreamQueued(stream_);
    return std::max(0, q);
}

void AudioSink::clear() {
    if (!stream_) return;
    SDL_ClearAudioStream(stream_);
}

void AudioSink::setMuted(bool muted) {
    muted_ = muted;
    if (muted_) {
        clear();
    }
}

void AudioSink::unlockWebAudio() {
#ifdef __EMSCRIPTEN__
    js_unlock_web_audio();
#endif
}

void AudioSink::shutdown() {
    if (stream_) {
        SDL_ClearAudioStream(stream_);
        SDL_DestroyAudioStream(stream_);
        stream_ = nullptr;
    }
}

}  // namespace platform

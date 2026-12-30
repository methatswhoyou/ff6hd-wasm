#pragma once

#include <cstddef>
#include <cstdint>

struct SDL_AudioStream;

namespace platform {

// Single-threaded SDL3 push audio sink backed by Web Audio via Emscripten SDL3 port.
// Replaces ff6hd audio worker 0x21a540 (SDL_OpenAudioDeviceStream, SDL_PutAudioStreamData,
// SDL_GetAudioStreamQueued, SDL_ClearAudioStream, SDL_ResumeAudioStreamDevice, SDL_DestroyAudioStream).
class AudioSink {
public:
    AudioSink() = default;
    ~AudioSink();

    AudioSink(const AudioSink&) = delete;
    AudioSink& operator=(const AudioSink&) = delete;

    // Initializes SDL_INIT_AUDIO (if needed), opens SDL_AUDIO_S16 playback stream,
    // pre-fills 2400 stereo frames (0x2580 bytes, matching ff6hd) of silence, and resumes device.
    bool init(int sampleRate = 48000, int channels = 2);

    // Pushes interleaved signed 16-bit PCM frames into the stream.
    // Returns true if muted or successfully queued (drops frames when queue exceeds ~200 ms latency cap).
    bool pushSamples(const int16_t* interleavedSamples, size_t frameCount);

    int queuedBytes() const;
    void clear();
    void setMuted(bool muted);
    bool isMuted() const { return muted_; }
    bool isOpen() const { return stream_ != nullptr; }
    int sampleRate() const { return sampleRate_; }
    int channels() const { return channels_; }

    // Attempts to resume browser Web Audio AudioContext if suspended (call on user gestures).
    void unlockWebAudio();

    void shutdown();

private:
    SDL_AudioStream* stream_ = nullptr;
    int sampleRate_ = 48000;
    int channels_ = 2;
    int maxQueuedBytes_ = 0;
    bool muted_ = false;
};

}  // namespace platform

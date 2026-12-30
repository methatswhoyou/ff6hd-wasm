#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <webgpu/webgpu_cpp.h>

namespace gfx_wgpu {

class Context {
public:
    using InitCallback = std::function<void(bool ok, const std::string& error)>;

    Context() = default;
    ~Context() = default;

    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    // Asynchronously initializes Instance -> (optional Surface) -> Adapter -> Device -> Queue.
    // Must NOT be blocked with a spin loop in single-threaded Emscripten.
    void initAsync(const char* canvasSelector, InitCallback onReady);

    bool isReady() const { return ready_; }
    const wgpu::Instance& instance() const { return instance_; }
    const wgpu::Adapter& adapter() const { return adapter_; }
    const wgpu::Device& device() const { return device_; }
    const wgpu::Queue& queue() const { return queue_; }
    const wgpu::Surface& surface() const { return surface_; }

    wgpu::TextureFormat configureSurface(uint32_t width, uint32_t height);
    wgpu::TextureFormat surfaceFormat() const { return surfaceFormat_; }
    wgpu::TextureView acquireSurfaceView();

    wgpu::CommandEncoder createEncoder(const char* label = nullptr) const;
    void submit(const wgpu::CommandBuffer& cmd) const;
    void submit(wgpu::CommandEncoder& encoder, const char* label = nullptr) const;

    uint32_t uncapturedErrorCount() const { return uncapturedErrors_; }
    const std::string& firstError() const { return firstError_; }
    const std::string& lastError() const { return lastError_; }
    void resetErrors() {
        uncapturedErrors_ = 0;
        repeatedSameError_ = 0;
        firstError_.clear();
        lastError_.clear();
    }

private:
    wgpu::Instance instance_;
    wgpu::Surface surface_;
    wgpu::TextureFormat surfaceFormat_ = wgpu::TextureFormat::BGRA8Unorm;
    wgpu::Adapter adapter_;
    wgpu::Device device_;
    wgpu::Queue queue_;
    bool ready_ = false;
    uint32_t uncapturedErrors_ = 0;
    uint32_t repeatedSameError_ = 0;
    std::string firstError_;
    std::string lastError_;
};

}  // namespace gfx_wgpu

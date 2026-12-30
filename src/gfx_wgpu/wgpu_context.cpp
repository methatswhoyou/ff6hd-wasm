#include "wgpu_context.hpp"

#include <cstdio>

namespace gfx_wgpu {

void Context::initAsync(const char* canvasSelector, InitCallback onReady) {
    instance_ = wgpu::CreateInstance(nullptr);
    if (!instance_) {
        onReady(false, "wgpu::CreateInstance failed");
        return;
    }

    if (canvasSelector && canvasSelector[0] != '\0') {
        wgpu::EmscriptenSurfaceSourceCanvasHTMLSelector canvasSrc{};
        canvasSrc.selector = canvasSelector;
        wgpu::SurfaceDescriptor surfDesc{};
        surfDesc.nextInChain = &canvasSrc;
        surface_ = instance_.CreateSurface(&surfDesc);
    }

    wgpu::RequestAdapterOptions opts{};
    opts.powerPreference = wgpu::PowerPreference::HighPerformance;
    if (surface_) {
        opts.compatibleSurface = surface_;
    }

    struct InitState {
        Context* self = nullptr;
        InitCallback cb;
    };
    auto* state = new InitState{this, std::move(onReady)};

    instance_.RequestAdapter(
        &opts, wgpu::CallbackMode::AllowSpontaneous,
        [](wgpu::RequestAdapterStatus status, wgpu::Adapter adapter, wgpu::StringView message, InitState* st) {
            if (status != wgpu::RequestAdapterStatus::Success || !adapter) {
                std::string msg = message.data ? std::string(message.data, message.length) : "unknown error";
                auto cb = std::move(st->cb);
                delete st;
                cb(false, "RequestAdapter failed: " + msg);
                return;
            }
            st->self->adapter_ = std::move(adapter);

            wgpu::Limits supported{};
            st->self->adapter_.GetLimits(&supported);

            wgpu::Limits reqLimits{};
            bool needLimits = false;
            if (supported.maxColorAttachmentBytesPerSample > 32u) {
                reqLimits.maxColorAttachmentBytesPerSample =
                    (supported.maxColorAttachmentBytesPerSample < 128u)
                        ? supported.maxColorAttachmentBytesPerSample
                        : 128u;
                needLimits = true;
            }
            if (supported.maxSampledTexturesPerShaderStage > 16u) {
                reqLimits.maxSampledTexturesPerShaderStage =
                    (supported.maxSampledTexturesPerShaderStage < 32u)
                        ? supported.maxSampledTexturesPerShaderStage
                        : 32u;
                needLimits = true;
            }
            if (supported.maxTextureArrayLayers > 256u) {
                reqLimits.maxTextureArrayLayers =
                    (supported.maxTextureArrayLayers < 1024u)
                        ? supported.maxTextureArrayLayers
                        : 1024u;
                needLimits = true;
            }

            wgpu::DeviceDescriptor devDesc{};
            devDesc.label = "ff6hd_wgpu_device";
            if (needLimits) {
                devDesc.requiredLimits = &reqLimits;
            }
            devDesc.SetUncapturedErrorCallback(
                [](const wgpu::Device&, wgpu::ErrorType type, wgpu::StringView errMsg, Context* self) {
                    ++self->uncapturedErrors_;
                    const std::string msg = errMsg.data ? std::string(errMsg.data, errMsg.length) : "unknown wgpu error";
                    if (self->firstError_.empty()) {
                        self->firstError_ = msg;
                    }
                    if (msg == self->lastError_) {
                        ++self->repeatedSameError_;
                        if (self->repeatedSameError_ < 3u) {
                            std::fprintf(stderr, "[gfx_wgpu] Uncaptured error (%u): %s\n",
                                         static_cast<unsigned>(type), msg.c_str());
                        } else if (self->repeatedSameError_ == 3u) {
                            std::fprintf(stderr, "[gfx_wgpu] (suppressing further identical error repeats)\n");
                        }
                    } else {
                        self->repeatedSameError_ = 0u;
                        self->lastError_ = msg;
                        std::fprintf(stderr, "[gfx_wgpu] Uncaptured error (%u): %s\n",
                                     static_cast<unsigned>(type), msg.c_str());
                    }
                },
                st->self);

            st->self->adapter_.RequestDevice(
                &devDesc, wgpu::CallbackMode::AllowSpontaneous,
                [](wgpu::RequestDeviceStatus dStatus, wgpu::Device device, wgpu::StringView dMsg, InitState* st2) {
                    auto cb2 = std::move(st2->cb);
                    Context* self = st2->self;
                    delete st2;
                    if (dStatus != wgpu::RequestDeviceStatus::Success || !device) {
                        std::string msg = dMsg.data ? std::string(dMsg.data, dMsg.length) : "unknown error";
                        cb2(false, "RequestDevice failed: " + msg);
                        return;
                    }
                    self->device_ = std::move(device);
                    self->queue_ = self->device_.GetQueue();
                    self->ready_ = true;
                    cb2(true, {});
                },
                st);
        },
        state);
}

wgpu::TextureFormat Context::configureSurface(uint32_t width, uint32_t height) {
    if (!surface_ || !adapter_ || !device_) {
        return wgpu::TextureFormat::Undefined;
    }
    wgpu::SurfaceCapabilities caps{};
    surface_.GetCapabilities(adapter_, &caps);
    surfaceFormat_ = (caps.formatCount > 0 && caps.formats != nullptr)
                         ? caps.formats[0]
                         : wgpu::TextureFormat::BGRA8Unorm;
    wgpu::CompositeAlphaMode alphaMode = (caps.alphaModeCount > 0 && caps.alphaModes != nullptr)
                                             ? caps.alphaModes[0]
                                             : wgpu::CompositeAlphaMode::Opaque;

    wgpu::SurfaceConfiguration cfg{};
    cfg.device = device_;
    cfg.format = surfaceFormat_;
    cfg.usage = wgpu::TextureUsage::RenderAttachment;
    cfg.alphaMode = alphaMode;
    cfg.width = width;
    cfg.height = height;
    cfg.presentMode = wgpu::PresentMode::Fifo;
    surface_.Configure(&cfg);
    return surfaceFormat_;
}

wgpu::TextureView Context::acquireSurfaceView() {
    if (!surface_) return {};
    wgpu::SurfaceTexture st{};
    surface_.GetCurrentTexture(&st);
    if ((st.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessOptimal &&
         st.status != wgpu::SurfaceGetCurrentTextureStatus::SuccessSuboptimal) ||
        !st.texture) {
        return {};
    }
    return st.texture.CreateView();
}

wgpu::CommandEncoder Context::createEncoder(const char* label) const {
    wgpu::CommandEncoderDescriptor desc{};
    if (label) desc.label = label;
    return device_.CreateCommandEncoder(&desc);
}

void Context::submit(const wgpu::CommandBuffer& cmd) const {
    queue_.Submit(1, &cmd);
}

void Context::submit(wgpu::CommandEncoder& encoder, const char* label) const {
    wgpu::CommandBufferDescriptor desc{};
    if (label) desc.label = label;
    wgpu::CommandBuffer cmd = encoder.Finish(&desc);
    queue_.Submit(1, &cmd);
}

}  // namespace gfx_wgpu

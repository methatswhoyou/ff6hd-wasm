#include <cstdio>
#include <cstring>
#include <string>

#include <SDL3/SDL.h>
#include <emscripten/emscripten.h>
#include <webgpu/webgpu_cpp.h>

namespace {

constexpr const char* kTestWgsl = R"(
@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5, -0.5),
        vec2<f32>( 0.0,  0.5)
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.2, 0.7, 0.9, 1.0);
}
)";

wgpu::Instance gInstance;
wgpu::Adapter gAdapter;
wgpu::Device gDevice;
wgpu::ShaderModule gShader;
bool gDone = false;

void onDeviceReady(wgpu::RequestDeviceStatus status, wgpu::Device device, wgpu::StringView message) {
    if (status != wgpu::RequestDeviceStatus::Success || !device) {
        std::printf("WGPU_DEVICE_UNAVAILABLE: %.*s\n", static_cast<int>(message.length),
                    message.data ? message.data : "");
        gDone = true;
        return;
    }
    gDevice = std::move(device);

    wgpu::ShaderSourceWGSL wgslDesc{};
    wgslDesc.code = kTestWgsl;
    wgpu::ShaderModuleDescriptor smDesc{};
    smDesc.nextInChain = &wgslDesc;
    smDesc.label = "ff6hd_smoke_wgsl";

    gShader = gDevice.CreateShaderModule(&smDesc);
    if (gShader) {
        std::printf("WGPU_SHADER_MODULE_OK\n");
    } else {
        std::printf("WGPU_SHADER_MODULE_FAIL\n");
    }
    gDone = true;
}

void onAdapterReady(wgpu::RequestAdapterStatus status, wgpu::Adapter adapter, wgpu::StringView message) {
    if (status != wgpu::RequestAdapterStatus::Success || !adapter) {
        std::printf("WGPU_ADAPTER_UNAVAILABLE: %.*s\n", static_cast<int>(message.length),
                    message.data ? message.data : "");
        gDone = true;
        return;
    }
    gAdapter = std::move(adapter);

    wgpu::DeviceDescriptor devDesc{};
    devDesc.label = "ff6hd_wgpu_device";
    gAdapter.RequestDevice(&devDesc, wgpu::CallbackMode::AllowSpontaneous, onDeviceReady);
}

}  // namespace

int main() {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::printf("SDL_INIT_FAIL: %s\n", SDL_GetError());
        return 1;
    }
    std::printf("SDL3_INIT_OK\n");

    gInstance = wgpu::CreateInstance(nullptr);
    if (!gInstance) {
        std::printf("WGPU_INSTANCE_FAIL\n");
        return 1;
    }
    std::printf("WGPU_INSTANCE_OK\n");

    wgpu::RequestAdapterOptions opts{};
    opts.powerPreference = wgpu::PowerPreference::HighPerformance;
    gInstance.RequestAdapter(&opts, wgpu::CallbackMode::AllowSpontaneous, onAdapterReady);
    return 0;
}

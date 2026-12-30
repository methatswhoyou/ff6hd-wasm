#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace platform {

struct PickedFile {
    std::string name;
    std::string virtualPath;
    std::vector<uint8_t> bytes;
};

// Replaces SDL_ShowOpenFileDialog (0x137ee20) using an HTML <input type="file"> element.
// Writes the picked file into targetDir in Emscripten FS and invokes onPicked on the main thread.
void showOpenFileDialog(const std::string& accept,
                        const std::string& targetDir,
                        std::function<void(bool ok, const PickedFile& file)> onPicked);

// Replaces SDL_ShowOpenFolderDialog (0x1371640) using <input type="file" webkitdirectory multiple>.
// Writes all picked files into targetDir in Emscripten FS and invokes onPicked.
void showOpenFolderDialog(const std::string& targetDir,
                          std::function<void(bool ok, const std::vector<PickedFile>& files)> onPicked);

// Replaces SDL_ShowSaveFileDialog (0x1389e00) via a Blob + <a download> trigger.
void showSaveFileDialog(const std::string& suggestedName,
                        const void* data,
                        size_t size,
                        const std::string& mimeType = "application/octet-stream");

// Replaces blocking SDL_ShowMessageBox / SDL_ShowSimpleMessageBox (0x285d90 / 0x2856b0)
// with non-blocking DOM status + console output.
void showNotification(const std::string& title, const std::string& message, bool isError = false);

// Replaces SDL_CreateProcessWithProperties (0x241bf0, shader cache worker).
// WebGPU compiles pipelines asynchronously in-process without spawning child OS processes.
struct WebProcessStub {
    static constexpr bool supported() { return false; }
};

}  // namespace platform

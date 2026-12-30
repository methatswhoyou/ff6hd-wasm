#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace platform {

// Persistent storage shim backed by Emscripten IDBFS mounted at /persist
// (with graceful MEMFS fallback when IndexedDB/IDBFS is unavailable).
// Replaces SDL_GetUserFolder (0x1380250) and desktop XDG_CONFIG_HOME paths.
void initStorageAsync(std::function<void(bool ok)> onReady);
void syncToDiskAsync(std::function<void(bool ok)> onDone = nullptr);

std::string userDataDir();
std::string configPath();
std::string sramPath(const std::string& romStem);
std::string saveStatePath(const std::string& romStem, int slot);
std::string romCacheDir();

bool ensureDirectory(const std::string& path);
bool writeFileBytes(const std::string& path, const void* data, size_t size);
bool readFileBytes(const std::string& path, std::vector<uint8_t>& out);
bool fileExists(const std::string& path);

}  // namespace platform

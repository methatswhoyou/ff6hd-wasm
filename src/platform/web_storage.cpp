#include "web_storage.hpp"

#include <cerrno>
#include <cstdio>
#include <fstream>
#include <sys/stat.h>
#include <unordered_map>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>

EM_JS(void, js_init_storage_async, (int cbId, int alreadyMounted), {
    const finish = (ok) => {
        Module.ccall('ff6_on_storage_sync', null, ['number', 'number'], [cbId, ok ? 1 : 0]);
    };
    try {
        if (!FS.analyzePath('/persist').exists) {
            FS.mkdir('/persist');
        }
        if (!alreadyMounted) {
            if (typeof IDBFS !== 'undefined') {
                try {
                    FS.mount(IDBFS, {}, '/persist');
                } catch (mountErr) {
                    console.warn('[storage] IDBFS mount skipped:', mountErr);
                }
            } else {
                console.warn('[storage] IDBFS unavailable, falling back to MEMFS');
                finish(false);
                return;
            }
        }
        if (typeof IDBFS !== 'undefined') {
            FS.syncfs(true, function(err) {
                if (err) {
                    console.warn('[storage] syncfs(true) error:', err);
                    finish(false);
                } else {
                    finish(true);
                }
            });
        } else {
            finish(false);
        }
    } catch (err) {
        console.error('[storage] initStorageAsync failed:', err);
        finish(false);
    }
});

EM_JS(void, js_sync_to_disk_async, (int cbId, int hasCb), {
    const finish = (ok) => {
        if (hasCb) {
            Module.ccall('ff6_on_storage_sync', null, ['number', 'number'], [cbId, ok ? 1 : 0]);
        }
    };
    try {
        if (typeof IDBFS !== 'undefined') {
            FS.syncfs(false, function(err) {
                if (err) {
                    console.warn('[storage] syncfs(false) error:', err);
                    finish(false);
                } else {
                    finish(true);
                }
            });
        } else {
            finish(false);
        }
    } catch (err) {
        console.error('[storage] syncToDiskAsync failed:', err);
        finish(false);
    }
});
#endif

namespace platform {

namespace {

int gNextCbId = 1;
std::unordered_map<int, std::function<void(bool)>> gSyncCallbacks;
bool gStorageMounted = false;

void invokeSyncCallback(int cbId, int ok) {
    auto it = gSyncCallbacks.find(cbId);
    if (it == gSyncCallbacks.end()) return;
    auto cb = std::move(it->second);
    gSyncCallbacks.erase(it);
    if (cb) cb(ok != 0);
}

void createStandardDirs() {
    ensureDirectory("/persist");
    ensureDirectory("/persist/config");
    ensureDirectory("/persist/saves");
    ensureDirectory("/persist/states");
    ensureDirectory("/persist/roms");
}

}  // namespace

#ifdef __EMSCRIPTEN__
extern "C" {
EMSCRIPTEN_KEEPALIVE void ff6_on_storage_sync(int cbId, int ok) {
    invokeSyncCallback(cbId, ok);
}
}
#endif

void initStorageAsync(std::function<void(bool ok)> onReady) {
#ifdef __EMSCRIPTEN__
    const int cbId = gNextCbId++;
    gSyncCallbacks[cbId] = [onReady = std::move(onReady)](bool ok) mutable {
        createStandardDirs();
        if (onReady) onReady(ok);
    };

    const int alreadyMounted = gStorageMounted ? 1 : 0;
    gStorageMounted = true;
    js_init_storage_async(cbId, alreadyMounted);
#else
    createStandardDirs();
    if (onReady) onReady(true);
#endif
}

void syncToDiskAsync(std::function<void(bool ok)> onDone) {
#ifdef __EMSCRIPTEN__
    const int cbId = gNextCbId++;
    if (onDone) {
        gSyncCallbacks[cbId] = std::move(onDone);
    }
    js_sync_to_disk_async(cbId, onDone ? 1 : 0);
#else
    if (onDone) onDone(true);
#endif
}

std::string userDataDir() {
    return "/persist";
}

std::string configPath() {
    return "/persist/config/config.ini";
}

std::string sramPath(const std::string& romStem) {
    return "/persist/saves/" + romStem + ".srm";
}

std::string saveStatePath(const std::string& romStem, int slot) {
    return "/persist/states/" + romStem + ".slot" + std::to_string(slot) + ".state";
}

std::string romCacheDir() {
    return "/persist/roms";
}

bool ensureDirectory(const std::string& path) {
    if (path.empty()) return false;
    std::string cur;
    cur.reserve(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' && cur.size() > 1) {
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                return false;
            }
        }
    }
    if (mkdir(path.c_str(), 0755) != 0 && errno != EEXIST) {
        return false;
    }
    return true;
}

bool writeFileBytes(const std::string& path, const void* data, size_t size) {
    const auto slash = path.find_last_of('/');
    if (slash != std::string::npos && slash > 0) {
        ensureDirectory(path.substr(0, slash));
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    if (size > 0 && data != nullptr) {
        ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
    return static_cast<bool>(ofs);
}

bool readFileBytes(const std::string& path, std::vector<uint8_t>& out) {
    out.clear();
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const auto endPos = ifs.tellg();
    if (endPos < 0) return false;
    out.resize(static_cast<size_t>(endPos));
    ifs.seekg(0, std::ios::beg);
    if (!out.empty()) {
        ifs.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
        if (!ifs) return false;
    }
    return true;
}

bool fileExists(const std::string& path) {
    struct stat st{};
    return stat(path.c_str(), &st) == 0;
}

}  // namespace platform

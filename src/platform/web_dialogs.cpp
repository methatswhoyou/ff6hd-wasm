#include "web_dialogs.hpp"
#include "web_storage.hpp"

#include <cstdio>
#include <unordered_map>

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>

EM_JS(void, js_show_open_file_dialog, (int cbId, const char* acceptPtr, const char* targetDirPtr), {
    const accept = UTF8ToString(acceptPtr);
    const targetDir = UTF8ToString(targetDirPtr);

    let input = document.getElementById('ff6-file-input');
    if (!input) {
        input = document.createElement('input');
        input.id = 'ff6-file-input';
        input.type = 'file';
        input.style.display = 'none';
        document.body.appendChild(input);
    }
    input.value = "";
    input.accept = accept || "";

    const sanitize = (s) => {
        const parts = s.replaceAll(String.fromCharCode(92), '/').split('/');
        const base = parts[parts.length - 1] || 'file.bin';
        return base.replace(/[^A-Za-z0-9._ -]/g, '_');
    };
    const ensureDir = (dir) => {
        const parts = dir.split('/').filter(Boolean);
        let cur = "";
        for (const p of parts) {
            cur += '/' + p;
            try {
                if (!FS.analyzePath(cur).exists) FS.mkdir(cur);
            } catch (_) {}
        }
    };

    let settled = false;
    const cleanup = () => {
        input.removeEventListener('change', onChange);
        input.removeEventListener('cancel', onCancel);
    };
    const onCancel = () => {
        if (settled) return;
        settled = true;
        cleanup();
        Module.ccall('ff6_on_file_picked', null, ['number', 'string', 'string', 'number'], [cbId, "", "", 0]);
    };
    const onChange = async () => {
        if (settled) return;
        settled = true;
        cleanup();
        const file = input.files && input.files[0];
        if (!file) {
            Module.ccall('ff6_on_file_picked', null, ['number', 'string', 'string', 'number'], [cbId, "", "", 0]);
            return;
        }
        try {
            const buf = await file.arrayBuffer();
            const bytes = new Uint8Array(buf);
            const safeName = sanitize(file.name);
            ensureDir(targetDir);
            let root = targetDir;
            while (root.endsWith('/')) root = root.slice(0, -1);
            const vpath = root + '/' + safeName;
            FS.writeFile(vpath, bytes);
            Module.ccall('ff6_on_file_picked', null, ['number', 'string', 'string', 'number'], [cbId, file.name, vpath, 1]);
        } catch (err) {
            console.error('[dialogs] failed to read picked file:', err);
            Module.ccall('ff6_on_file_picked', null, ['number', 'string', 'string', 'number'], [cbId, "", "", 0]);
        }
    };

    input.addEventListener('change', onChange);
    input.addEventListener('cancel', onCancel);
    try {
        input.click();
    } catch (err) {
        console.warn('[dialogs] input.click() suppressed (no user gesture):', err);
    }
});

EM_JS(void, js_show_open_folder_dialog, (int cbId, const char* targetDirPtr), {
    const targetDir = UTF8ToString(targetDirPtr);

    let input = document.getElementById('ff6-folder-input');
    if (!input) {
        input = document.createElement('input');
        input.id = 'ff6-folder-input';
        input.type = 'file';
        input.setAttribute('webkitdirectory', "");
        input.multiple = true;
        input.style.display = 'none';
        document.body.appendChild(input);
    }
    input.value = "";

    const sanitizeRel = (rel) => {
        return rel.replaceAll(String.fromCharCode(92), '/').split('/').filter(p => p && p !== '.' && p !== '..')
            .map(p => p.replace(/[^A-Za-z0-9._ -]/g, '_')).join('/');
    };
    const ensureDir = (dir) => {
        const parts = dir.split('/').filter(Boolean);
        let cur = "";
        for (const p of parts) {
            cur += '/' + p;
            try {
                if (!FS.analyzePath(cur).exists) FS.mkdir(cur);
            } catch (_) {}
        }
    };

    let settled = false;
    const cleanup = () => {
        input.removeEventListener('change', onChange);
        input.removeEventListener('cancel', onCancel);
    };
    const onCancel = () => {
        if (settled) return;
        settled = true;
        cleanup();
        Module.ccall('ff6_on_folder_done', null, ['number', 'number'], [cbId, 0]);
    };
    const onChange = async () => {
        if (settled) return;
        settled = true;
        cleanup();
        const list = input.files ? Array.from(input.files) : [];
        if (list.length === 0) {
            Module.ccall('ff6_on_folder_done', null, ['number', 'number'], [cbId, 0]);
            return;
        }
        try {
            let root = targetDir;
            while (root.endsWith('/')) root = root.slice(0, -1);
            ensureDir(root);
            for (const file of list) {
                const rel = sanitizeRel(file.webkitRelativePath || file.name);
                if (!rel) continue;
                const vpath = root + '/' + rel;
                const slash = vpath.lastIndexOf('/');
                if (slash > 0) ensureDir(vpath.slice(0, slash));
                const bytes = new Uint8Array(await file.arrayBuffer());
                FS.writeFile(vpath, bytes);
                Module.ccall('ff6_on_folder_file', null, ['number', 'string', 'string'], [cbId, rel, vpath]);
            }
            Module.ccall('ff6_on_folder_done', null, ['number', 'number'], [cbId, 1]);
        } catch (err) {
            console.error('[dialogs] failed reading picked folder:', err);
            Module.ccall('ff6_on_folder_done', null, ['number', 'number'], [cbId, 0]);
        }
    };

    input.addEventListener('change', onChange);
    input.addEventListener('cancel', onCancel);
    try {
        input.click();
    } catch (err) {
        console.warn('[dialogs] folder input.click() suppressed:', err);
    }
});

EM_JS(void, js_show_save_file_dialog, (const char* namePtr, const void* dataPtr, int size, const char* mimePtr), {
    const name = UTF8ToString(namePtr);
    const mime = UTF8ToString(mimePtr);

    const copy = new Uint8Array(size);
    if (size > 0 && dataPtr !== 0) {
        copy.set(HEAPU8.subarray(dataPtr, dataPtr + size));
    }
    window.__ff6LastDownload = { name: name, size: size, mimeType: mime };

    try {
        const blob = new Blob([copy], { type: mime || 'application/octet-stream' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = name || 'download.bin';
        a.style.display = 'none';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (err) {
        console.error('[dialogs] Blob download failed:', err);
    }
});

EM_JS(void, js_show_notification, (const char* titlePtr, const char* msgPtr, int isErr), {
    const text = UTF8ToString(titlePtr) + ': ' + UTF8ToString(msgPtr);
    const el = document.getElementById('ff6-status');
    if (el) {
        el.textContent = text;
        el.dataset.level = isErr ? 'error' : 'info';
    }
});
#endif

namespace platform {

namespace {

int gNextDialogCbId = 1;
std::unordered_map<int, std::function<void(bool, const PickedFile&)>> gFileCallbacks;

struct FolderPending {
    std::vector<PickedFile> files;
    std::function<void(bool, const std::vector<PickedFile>&)> cb;
};
std::unordered_map<int, FolderPending> gFolderCallbacks;

}  // namespace

#ifdef __EMSCRIPTEN__
extern "C" {

EMSCRIPTEN_KEEPALIVE void ff6_on_file_picked(int cbId, const char* name, const char* vpath, int ok) {
    auto it = gFileCallbacks.find(cbId);
    if (it == gFileCallbacks.end()) return;
    auto cb = std::move(it->second);
    gFileCallbacks.erase(it);

    PickedFile picked{};
    if (ok && name && vpath) {
        picked.name = name;
        picked.virtualPath = vpath;
        readFileBytes(picked.virtualPath, picked.bytes);
    }
    if (cb) cb(ok != 0, picked);
}

EMSCRIPTEN_KEEPALIVE void ff6_on_folder_file(int cbId, const char* name, const char* vpath) {
    auto it = gFolderCallbacks.find(cbId);
    if (it == gFolderCallbacks.end()) return;
    if (!name || !vpath) return;
    PickedFile pf{};
    pf.name = name;
    pf.virtualPath = vpath;
    readFileBytes(pf.virtualPath, pf.bytes);
    it->second.files.push_back(std::move(pf));
}

EMSCRIPTEN_KEEPALIVE void ff6_on_folder_done(int cbId, int ok) {
    auto it = gFolderCallbacks.find(cbId);
    if (it == gFolderCallbacks.end()) return;
    auto pending = std::move(it->second);
    gFolderCallbacks.erase(it);
    if (pending.cb) pending.cb(ok != 0, pending.files);
}

}  // extern "C"
#endif

void showOpenFileDialog(const std::string& accept,
                        const std::string& targetDir,
                        std::function<void(bool ok, const PickedFile& file)> onPicked) {
    ensureDirectory(targetDir);
#ifdef __EMSCRIPTEN__
    const int cbId = gNextDialogCbId++;
    gFileCallbacks[cbId] = std::move(onPicked);
    js_show_open_file_dialog(cbId, accept.c_str(), targetDir.c_str());
#else
    (void)accept;
    if (onPicked) onPicked(false, PickedFile{});
#endif
}

void showOpenFolderDialog(const std::string& targetDir,
                          std::function<void(bool ok, const std::vector<PickedFile>& files)> onPicked) {
    ensureDirectory(targetDir);
#ifdef __EMSCRIPTEN__
    const int cbId = gNextDialogCbId++;
    gFolderCallbacks[cbId] = FolderPending{{}, std::move(onPicked)};
    js_show_open_folder_dialog(cbId, targetDir.c_str());
#else
    if (onPicked) onPicked(false, {});
#endif
}

void showSaveFileDialog(const std::string& suggestedName,
                        const void* data,
                        size_t size,
                        const std::string& mimeType) {
#ifdef __EMSCRIPTEN__
    js_show_save_file_dialog(suggestedName.c_str(), data, static_cast<int>(size), mimeType.c_str());
#else
    (void)suggestedName;
    (void)data;
    (void)size;
    (void)mimeType;
#endif
}

void showNotification(const std::string& title, const std::string& message, bool isError) {
    if (isError) {
        std::fprintf(stderr, "[ERROR] %s: %s\n", title.c_str(), message.c_str());
    } else {
        std::printf("[INFO] %s: %s\n", title.c_str(), message.c_str());
    }
    std::fflush(isError ? stderr : stdout);
#ifdef __EMSCRIPTEN__
    js_show_notification(title.c_str(), message.c_str(), isError ? 1 : 0);
#endif
}

}  // namespace platform

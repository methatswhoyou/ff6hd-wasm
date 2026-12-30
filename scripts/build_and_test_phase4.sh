#!/usr/bin/env bash
set -euo pipefail

# Source shell environment before strict -u (Ubuntu .bashrc references unset vars)
set +u
source "$HOME/.bashrc"
set -u

ROOT="/home/antigravity/ff6hd-wasm"
GFX_DIR="${ROOT}/src/gfx_wgpu"
PLAT_DIR="${ROOT}/src/platform"
WEB_DIR="${ROOT}/web"
OUT_HTML="${WEB_DIR}/test_phase4_platform.html"
OUT_WASM="${WEB_DIR}/test_phase4_platform.wasm"

mkdir -p "$WEB_DIR"

echo "=== 1. Compiling Phase 4 platform suite (single-threaded, emdawnwebgpu + sdl3 + freetype + IDBFS) ==="
em++ -std=c++20 -O2 -Wall -Wextra \
  "${GFX_DIR}/wgpu_formats.cpp" \
  "${GFX_DIR}/wgpu_context.cpp" \
  "${GFX_DIR}/wgpu_resources.cpp" \
  "${GFX_DIR}/wgpu_pipeline.cpp" \
  "${GFX_DIR}/wgpu_passes.cpp" \
  "${PLAT_DIR}/web_storage.cpp" \
  "${PLAT_DIR}/web_dialogs.cpp" \
  "${PLAT_DIR}/web_audio.cpp" \
  "${PLAT_DIR}/font_atlas.cpp" \
  "${PLAT_DIR}/web_app_loop.cpp" \
  "${PLAT_DIR}/test_phase4_platform.cpp" \
  --use-port=emdawnwebgpu \
  --use-port=sdl3 \
  --use-port=freetype \
  -lidbfs.js \
  -sFORCE_FILESYSTEM=1 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=64MB \
  -sEXIT_RUNTIME=0 \
  -sASYNCIFY=0 \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,FS,UTF8ToString,stringToUTF8 \
  --shell-file "${WEB_DIR}/shell.html" \
  --embed-file "${ROOT}/extracted/assets/fonts/ui-japanese.ttf@/assets/fonts/ui-japanese.ttf" \
  -o "$OUT_HTML"

echo "=== 2. Validating Wasm binary ==="
wasm-validate "$OUT_WASM"
ls -lh "${WEB_DIR}/test_phase4_platform."*

echo "=== 3. Running Phase 4 tests (10-14) in headless Chromium ==="
python3 - "$WEB_DIR" << 'EOF'
import socket, subprocess, sys, time
from playwright.sync_api import sync_playwright

web_dir = sys.argv[1]
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()

srv = subprocess.Popen(
    [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", web_dir],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    time.sleep(0.5)
    base_url = f"http://127.0.0.1:{port}/test_phase4_platform.html"
    page_errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=[
            "--enable-unsafe-webgpu",
            "--enable-features=Vulkan",
            "--use-angle=swiftshader-webgl",
            "--enable-unsafe-swiftshader",
            "--autoplay-policy=no-user-gesture-required",
        ])
        context = browser.new_context()
        page = context.new_page()
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        # Pass 1: write config + SRAM to IDBFS and sync to IndexedDB
        page.goto(f"{base_url}?phase4_step=write", wait_until="networkidle")
        page.wait_for_function(
            """() => {
                const v = document.getElementById('output')?.value || '';
                return v.includes('IDBFS_WRITE_DONE') || v.includes('IDBFS_WRITE_FAIL');
            }""",
            timeout=30000,
        )
        write_out = page.evaluate("() => document.getElementById('output')?.value || ''")
        print("--- PASS 1 (IDBFS WRITE) ---")
        print(write_out.strip())
        if "IDBFS_WRITE_DONE" not in write_out:
            sys.exit(1)

        # Pass 2: reload page in same context, verify persistence + run Tests 10-14
        page.goto(f"{base_url}?phase4_step=verify", wait_until="networkidle")
        page.wait_for_function(
            """() => {
                const v = document.getElementById('output')?.value || '';
                return v.includes('READY_FOR_FILE_PICK') || v.includes('TEST_FAIL wgpu_init');
            }""",
            timeout=30000,
        )
        # Supply synthetic ROM file to the armed HTML <input type="file">
        rom_bytes = b"FF6TESTROM" + bytes(range(64))
        page.locator("#ff6-file-input").set_input_files({
            "name": "test_ff6.sfc",
            "mimeType": "application/octet-stream",
            "buffer": rom_bytes,
        })

        page.wait_for_function(
            """() => {
                const v = document.getElementById('output')?.value || '';
                return v.includes('ALL_PHASE4_TESTS_PASSED') || v.includes('PHASE4_SUITE_DONE') || v.includes('TEST_FAIL wgpu_init');
            }""",
            timeout=45000,
        )
        out = page.evaluate("() => document.getElementById('output')?.value || ''")
        last_dl = page.evaluate("() => window.__ff6LastDownload || null")
        browser.close()

    print("--- PASS 2 (TESTS 10-14) ---")
    print(out.strip())
    print("--- LAST DOWNLOAD ---", last_dl)
    print("--- PAGE ERRORS ---", page_errors)
    if page_errors:
        sys.exit(1)
    if not last_dl or last_dl.get("name") != "ff6_export.srm" or last_dl.get("size") != 256:
        print("DOWNLOAD CHECK FAILED:", last_dl)
        sys.exit(1)
    if "ALL_PHASE4_TESTS_PASSED (5/5)" not in out:
        sys.exit(1)
finally:
    srv.terminate()
    srv.wait(timeout=5)
EOF

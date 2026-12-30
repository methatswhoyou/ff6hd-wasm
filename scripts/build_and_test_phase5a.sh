#!/usr/bin/env bash
set -euo pipefail

# Source shell environment before strict -u (Ubuntu .bashrc references unset vars)
set +u
source "$HOME/.bashrc"
set -u

ROOT="/home/antigravity/ff6hd-wasm"
LS_DIR="${ROOT}/third_party/LakeSnes/snes"
OBJ_DIR="${ROOT}/work/obj_lakesnes"
GFX_DIR="${ROOT}/src/gfx_wgpu"
PLAT_DIR="${ROOT}/src/platform"
EMU_DIR="${ROOT}/src/emu"
REN_DIR="${ROOT}/src/render"
APP_DIR="${ROOT}/src/app"
WGSL_DIR="${ROOT}/generated/wgsl"
WEB_DIR="${ROOT}/web"

mkdir -p "$OBJ_DIR" "$WEB_DIR" "${ROOT}/analysis"

echo "=== 1. Compiling LakeSnes C core (single-threaded, -O2 -std=c11) ==="
LS_OBJS=()
for src in "${LS_DIR}"/*.c; do
  base="$(basename "$src" .c)"
  obj="${OBJ_DIR}/${base}.o"
  emcc -std=c11 -O2 -c "$src" -o "$obj"
  LS_OBJS+=("$obj")
done

echo "=== 2. Linking test_phase5a_emu (Tests 15-19, NO ROM embedded) ==="
em++ -std=c++20 -O2 -Wall -Wextra \
  "${GFX_DIR}/wgpu_formats.cpp" \
  "${GFX_DIR}/wgpu_context.cpp" \
  "${GFX_DIR}/wgpu_resources.cpp" \
  "${GFX_DIR}/wgpu_pipeline.cpp" \
  "${GFX_DIR}/wgpu_passes.cpp" \
  "${EMU_DIR}/snes_emulator.cpp" \
  "${REN_DIR}/snes_gpu_state.cpp" \
  "${REN_DIR}/flat2d_renderer.cpp" \
  "${APP_DIR}/test_phase5a_emu.cpp" \
  "${LS_OBJS[@]}" \
  --use-port=emdawnwebgpu \
  --use-port=sdl3 \
  -sFORCE_FILESYSTEM=1 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=64MB \
  -sEXIT_RUNTIME=0 \
  -sASYNCIFY=0 \
  -sEXPORTED_FUNCTIONS=_main,_malloc,_free,_ff6_test_start \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,FS,UTF8ToString,stringToUTF8 \
  --shell-file "${WEB_DIR}/shell.html" \
  --embed-file "${WGSL_DIR}/common_fullscreen.vert.wgsl@/wgsl/common_fullscreen.vert.wgsl" \
  --embed-file "${WGSL_DIR}/flat2d.frag.wgsl@/wgsl/flat2d.frag.wgsl" \
  --embed-file "${WGSL_DIR}/aa_native.comp.wgsl@/wgsl/aa_native.comp.wgsl" \
  -o "${WEB_DIR}/test_phase5a_emu.html"

echo "=== 3. Validating Wasm binary ==="
wasm-validate "${WEB_DIR}/test_phase5a_emu.wasm"
ls -lh "${WEB_DIR}/test_phase5a_emu."*

echo "=== 4. Running Phase 5A tests (15-19) in headless Chromium ==="
python3 - "$ROOT" << 'EOF'
import socket, subprocess, sys, time
from playwright.sync_api import sync_playwright

root = sys.argv[1]
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()

srv = subprocess.Popen(
    [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", root],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    time.sleep(0.5)
    test_url = f"http://127.0.0.1:{port}/web/test_phase5a_emu.html"
    shot_path = f"{root}/analysis/phase5a_ff6_boot.png"
    page_errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(args=[
            "--enable-unsafe-webgpu",
            "--enable-features=Vulkan",
            "--use-angle=swiftshader-webgl",
            "--enable-unsafe-swiftshader",
            "--autoplay-policy=no-user-gesture-required",
        ])
        page = browser.new_page(viewport={"width": 960, "height": 800})
        page.on("pageerror", lambda e: page_errors.append(str(e)))

        # Automated Tests 15-19 booting real FF3/FF6 ROM
        page.goto(test_url, wait_until="networkidle")
        page.wait_for_function(
            """() => {
                const v = document.getElementById('output')?.value || '';
                return v.includes('ALL_PHASE5A_TESTS_PASSED') || v.includes('PHASE5A_SUITE_DONE') || v.includes('TEST_FAIL wgpu_init') || v.includes('TEST_FAIL rom_fetch');
            }""",
            timeout=90000,
        )
        test_out = page.evaluate("() => document.getElementById('output')?.value || ''")
        page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        page.locator("#canvas").screenshot(path=shot_path)
        browser.close()

    print("--- TEST_PHASE5A_EMU OUTPUT ---")
    print(test_out.strip())
    print("--- SCREENSHOT ---", shot_path)
    print("--- TEST PAGE ERRORS ---", page_errors)
    if page_errors:
        sys.exit(1)
    if "ALL_PHASE5A_TESTS_PASSED (5/5)" not in test_out:
        sys.exit(1)
finally:
    srv.terminate()
    srv.wait(timeout=5)
EOF

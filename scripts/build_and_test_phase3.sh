#!/usr/bin/env bash
set -euo pipefail

# Source shell environment before strict -u (Ubuntu .bashrc references unset vars)
set +u
source "$HOME/.bashrc"
set -u

ROOT="/home/antigravity/ff6hd-wasm"
SRC_DIR="${ROOT}/src/gfx_wgpu"
WEB_DIR="${ROOT}/web"
OUT_HTML="${WEB_DIR}/test_phase3_wgpu.html"
OUT_WASM="${WEB_DIR}/test_phase3_wgpu.wasm"

mkdir -p "$WEB_DIR"

echo "=== 1. Compiling Phase 3 WebGPU suite (single-threaded, emdawnwebgpu + sdl3) ==="
em++ -std=c++20 -O2 -Wall -Wextra \
  "${SRC_DIR}/wgpu_formats.cpp" \
  "${SRC_DIR}/wgpu_context.cpp" \
  "${SRC_DIR}/wgpu_resources.cpp" \
  "${SRC_DIR}/wgpu_pipeline.cpp" \
  "${SRC_DIR}/wgpu_passes.cpp" \
  "${SRC_DIR}/shader_registry.cpp" \
  "${SRC_DIR}/terrain_lod_wgpu.cpp" \
  "${SRC_DIR}/test_phase3_wgpu.cpp" \
  --use-port=emdawnwebgpu \
  --use-port=sdl3 \
  --embed-file "${SRC_DIR}/shaders_custom/bokeh_extract_wgpu.comp.wgsl@/bokeh_extract_wgpu.comp.wgsl" \
  -sEXIT_RUNTIME=0 \
  -sASYNCIFY=0 \
  -o "$OUT_HTML"

echo "=== 2. Validating Wasm binary ==="
wasm-validate "$OUT_WASM"
ls -lh "${WEB_DIR}/test_phase3_wgpu."*

echo "=== 3. Running Phase 3 tests (7-9) in headless Chromium ==="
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
    url = f"http://127.0.0.1:{port}/test_phase3_wgpu.html"
    console_msgs, page_errors = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=[
            "--enable-unsafe-webgpu",
            "--enable-features=Vulkan",
            "--use-angle=swiftshader-webgl",
            "--enable-unsafe-swiftshader",
        ])
        page = browser.new_page()
        page.on("console", lambda m: console_msgs.append(m.text))
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.goto(url, wait_until="networkidle")
        page.wait_for_function(
            """() => {
                const v = document.getElementById('output')?.value || '';
                return v.includes('ALL_PHASE3_TESTS_PASSED') || v.includes('PHASE3_SUITE_DONE') || v.includes('TEST_FAIL');
            }""",
            timeout=30000,
        )
        out = page.evaluate("() => document.getElementById('output')?.value || ''")
        browser.close()

    print("--- BROWSER OUTPUT ---")
    print(out.strip())
    print("--- PAGE ERRORS ---", page_errors)
    if page_errors:
        sys.exit(1)
    if "ALL_PHASE3_TESTS_PASSED (3/3)" not in out:
        sys.exit(1)
finally:
    srv.terminate()
    srv.wait(timeout=5)
EOF

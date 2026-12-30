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
FF6_DIR="${ROOT}/src/ff6"
REN_DIR="${ROOT}/src/render"
APP_DIR="${ROOT}/src/app"
WGSL_DIR="${ROOT}/generated/wgsl"
GAME_DIR="${ROOT}/extracted/src/game"
WEB_DIR="${ROOT}/web"

mkdir -p "$OBJ_DIR" "$WEB_DIR" "${ROOT}/analysis"

echo "=== 1. Ensuring LakeSnes C core objects ==="
LS_OBJS=()
for src in "${LS_DIR}"/*.c; do
  base="$(basename "$src" .c)"
  obj="${OBJ_DIR}/${base}.o"
  if [ ! -f "$obj" ]; then
    emcc -std=c11 -O2 -c "$src" -o "$obj"
  fi
  LS_OBJS+=("$obj")
done

TSV_EMBEDS=(
  --embed-file "${GAME_DIR}/field_tiles.tsv@/game/field_tiles.tsv"
  --embed-file "${GAME_DIR}/field_tiles.overrides.tsv@/game/field_tiles.overrides.tsv"
  --embed-file "${GAME_DIR}/field_cliff_tiles.tsv@/game/field_cliff_tiles.tsv"
  --embed-file "${GAME_DIR}/field_tree_tiles.tsv@/game/field_tree_tiles.tsv"
  --embed-file "${GAME_DIR}/field_fence_tiles.tsv@/game/field_fence_tiles.tsv"
  --embed-file "${GAME_DIR}/field_fence_tiles_solitary.tsv@/game/field_fence_tiles_solitary.tsv"
  --embed-file "${GAME_DIR}/field_town_roof_tiles.tsv@/game/field_town_roof_tiles.tsv"
  --embed-file "${GAME_DIR}/field_tiles.roof_ownership.tsv@/game/field_tiles.roof_ownership.tsv"
  --embed-file "${GAME_DIR}/towns/house_terraces.tsv@/game/towns/house_terraces.tsv"
)

WORLD_WGSL_EMBEDS=(
  --embed-file "${WGSL_DIR}/world_hf_classify.comp.wgsl@/wgsl/world_hf_classify.comp.wgsl"
  --embed-file "${WGSL_DIR}/world_hf_blur.comp.wgsl@/wgsl/world_hf_blur.comp.wgsl"
  --embed-file "${WGSL_DIR}/world_hf_combine.comp.wgsl@/wgsl/world_hf_combine.comp.wgsl"
  --embed-file "${WGSL_DIR}/world_sky.frag.wgsl@/wgsl/world_sky.frag.wgsl"
  --embed-file "${WGSL_DIR}/world_depth.frag.wgsl@/wgsl/world_depth.frag.wgsl"
  --embed-file "${WGSL_DIR}/world_terrain.frag.wgsl@/wgsl/world_terrain.frag.wgsl"
  --embed-file "${WGSL_DIR}/world_blob.vert.wgsl@/wgsl/world_blob.vert.wgsl"
  --embed-file "${WGSL_DIR}/world_blob.frag.wgsl@/wgsl/world_blob.frag.wgsl"
)

BATTLE_WGSL_EMBEDS=(
  --embed-file "${WGSL_DIR}/battle_blob.vert.wgsl@/wgsl/battle_blob.vert.wgsl"
  --embed-file "${WGSL_DIR}/battle_blob.frag.wgsl@/wgsl/battle_blob.frag.wgsl"
  --embed-file "${WGSL_DIR}/battle_stage_shaft.vert.wgsl@/wgsl/battle_stage_shaft.vert.wgsl"
  --embed-file "${WGSL_DIR}/battle_stage_shaft.frag.wgsl@/wgsl/battle_stage_shaft.frag.wgsl"
  --embed-file "${WGSL_DIR}/battle_particle.vert.wgsl@/wgsl/battle_particle.vert.wgsl"
  --embed-file "${WGSL_DIR}/battle_particle.frag.wgsl@/wgsl/battle_particle.frag.wgsl"
  --embed-file "${WGSL_DIR}/battle_spell.vert.wgsl@/wgsl/battle_spell.vert.wgsl"
  --embed-file "${WGSL_DIR}/battle_spell_elemental.frag.wgsl@/wgsl/battle_spell_elemental.frag.wgsl"
  --embed-file "${WGSL_DIR}/battle_frost.frag.wgsl@/wgsl/battle_frost.frag.wgsl"
  --embed-file "${WGSL_DIR}/fx_glow.frag.wgsl@/wgsl/fx_glow.frag.wgsl"
)

echo "=== 2. Linking test_phase5d_battle (Tests 30-34, NO ROM embedded) ==="
em++ -std=c++20 -O2 -Wall -Wextra \
  "${GFX_DIR}/wgpu_formats.cpp" \
  "${GFX_DIR}/wgpu_context.cpp" \
  "${GFX_DIR}/wgpu_resources.cpp" \
  "${GFX_DIR}/wgpu_pipeline.cpp" \
  "${GFX_DIR}/wgpu_passes.cpp" \
  "${EMU_DIR}/snes_emulator.cpp" \
  "${FF6_DIR}/game_state.cpp" \
  "${FF6_DIR}/battle_state.cpp" \
  "${REN_DIR}/snes_gpu_state.cpp" \
  "${REN_DIR}/battle_renderer.cpp" \
  "${APP_DIR}/test_phase5d_battle.cpp" \
  "${LS_OBJS[@]}" \
  --use-port=emdawnwebgpu \
  --use-port=sdl3 \
  -sFORCE_FILESYSTEM=1 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=96MB \
  -sEXIT_RUNTIME=0 \
  -sASYNCIFY=0 \
  -sEXPORTED_FUNCTIONS=_main,_malloc,_free,_ff6_test5d_start \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,FS,UTF8ToString,stringToUTF8 \
  --shell-file "${WEB_DIR}/shell.html" \
  --embed-file "${WGSL_DIR}/common_fullscreen.vert.wgsl@/wgsl/common_fullscreen.vert.wgsl" \
  "${BATTLE_WGSL_EMBEDS[@]}" \
  -o "${WEB_DIR}/test_phase5d_battle.html"

echo "=== 3. Validating Wasm binary ==="
wasm-validate "${WEB_DIR}/test_phase5d_battle.wasm"
ls -lh "${WEB_DIR}/test_phase5d_battle."*

echo "=== 4. Running Phase 5D tests (30-34) in headless Chromium ==="
python3 - "$ROOT" << 'EOF'
import socket, struct, subprocess, sys, time, zlib
from playwright.sync_api import sync_playwright

root = sys.argv[1]
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()

def write_png(path, w, h, rgba):
    raw = b"".join(b"\x00" + bytes(rgba[y*w*4:(y+1)*w*4]) for y in range(h))
    def chunk(t, data):
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    open(path, "wb").write(png)

srv = subprocess.Popen(
    [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", root],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
)
try:
    time.sleep(0.5)
    test_url = f"http://127.0.0.1:{port}/web/test_phase5d_battle.html"
    png_path = f"{root}/analysis/phase5d_battle_hd2d.png"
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
        page.goto(test_url, wait_until="networkidle")
        page.wait_for_function(
            """() => {
                const v = document.getElementById('output')?.value || '';
                return v.includes('ALL_PHASE5D_TESTS_PASSED') || v.includes('PHASE5D_SUITE_DONE') || v.includes('TEST_FAIL wgpu_init') || v.includes('TEST_FAIL rom_fetch');
            }""",
            timeout=120000,
        )
        test_out = page.evaluate("() => document.getElementById('output')?.value || ''")
        px = page.evaluate("() => window.__ff6Phase5dPixels || null")
        if px:
            write_png(png_path, px["width"], px["height"], px["data"])
        browser.close()

    print("--- TEST_PHASE5D_BATTLE OUTPUT ---")
    print(test_out.strip())
    print("--- BATTLE HD-2D PNG ---", png_path, "saved=" + str(px is not None))
    print("--- TEST PAGE ERRORS ---", page_errors)
    if page_errors or px is None:
        sys.exit(1)
    if "ALL_PHASE5D_TESTS_PASSED (5/5)" not in test_out:
        sys.exit(1)
finally:
    srv.terminate()
    srv.wait(timeout=5)
EOF

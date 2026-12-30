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

SHOWCASE_WGSL_EMBEDS=(
  --embed-file "${WGSL_DIR}/post_bloom_down.frag.wgsl@/wgsl/post_bloom_down.frag.wgsl"
  --embed-file "${WGSL_DIR}/post_bloom_up.frag.wgsl@/wgsl/post_bloom_up.frag.wgsl"
  --embed-file "${WGSL_DIR}/post_final.frag.wgsl@/wgsl/post_final.frag.wgsl"
  --embed-file "${WGSL_DIR}/opening_storm_clouds.frag.wgsl@/wgsl/opening_storm_clouds.frag.wgsl"
  --embed-file "${WGSL_DIR}/opening_storm_bolts.frag.wgsl@/wgsl/opening_storm_bolts.frag.wgsl"
  --embed-file "${WGSL_DIR}/opening_title_logo.frag.wgsl@/wgsl/opening_title_logo.frag.wgsl"
  --embed-file "${WGSL_DIR}/ui_blur.frag.wgsl@/wgsl/ui_blur.frag.wgsl"
  --embed-file "${WGSL_DIR}/ui_backdrop.frag.wgsl@/wgsl/ui_backdrop.frag.wgsl"
  --embed-file "${WGSL_DIR}/ui_ui.vert.wgsl@/wgsl/ui_ui.vert.wgsl"
  --embed-file "${WGSL_DIR}/ui_ui.frag.wgsl@/wgsl/ui_ui.frag.wgsl"
)

ASSET_EMBEDS=(
  --embed-file "${ROOT}/extracted/assets/fonts/ui-japanese.ttf@/assets/fonts/ui-japanese.ttf"
  --embed-file "${ROOT}/extracted/assets/opening/title-sdf.png@/assets/opening/title-sdf.png"
)

echo "=== 2. Linking test_phase6_perf_parity (Tests 40-42, NO ROM embedded) ==="
em++ -std=c++20 -O2 -Wall -Wextra \
  "${GFX_DIR}/wgpu_formats.cpp" \
  "${GFX_DIR}/wgpu_context.cpp" \
  "${GFX_DIR}/wgpu_resources.cpp" \
  "${GFX_DIR}/wgpu_pipeline.cpp" \
  "${GFX_DIR}/wgpu_passes.cpp" \
  "${GFX_DIR}/terrain_lod_wgpu.cpp" \
  "${PLAT_DIR}/web_storage.cpp" \
  "${PLAT_DIR}/font_atlas.cpp" \
  "${EMU_DIR}/snes_emulator.cpp" \
  "${FF6_DIR}/game_state.cpp" \
  "${FF6_DIR}/field_tiles.cpp" \
  "${FF6_DIR}/field_geometry.cpp" \
  "${FF6_DIR}/world_state.cpp" \
  "${FF6_DIR}/battle_state.cpp" \
  "${REN_DIR}/snes_gpu_state.cpp" \
  "${REN_DIR}/flat2d_renderer.cpp" \
  "${REN_DIR}/field_renderer.cpp" \
  "${REN_DIR}/world_renderer.cpp" \
  "${REN_DIR}/battle_renderer.cpp" \
  "${REN_DIR}/opening_renderer.cpp" \
  "${REN_DIR}/post_pipeline.cpp" \
  "${REN_DIR}/ui_overlay.cpp" \
  "${APP_DIR}/test_phase6_perf_parity.cpp" \
  "${LS_OBJS[@]}" \
  --use-port=emdawnwebgpu \
  --use-port=sdl3 \
  --use-port=freetype \
  --use-port=zlib \
  -sFORCE_FILESYSTEM=1 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=96MB \
  -sEXIT_RUNTIME=0 \
  -sASYNCIFY=0 \
  -sEXPORTED_FUNCTIONS=_main,_malloc,_free,_ff6_test6_rom_ready \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,FS,UTF8ToString,stringToUTF8 \
  --shell-file "${WEB_DIR}/shell.html" \
  "${TSV_EMBEDS[@]}" \
  "${ASSET_EMBEDS[@]}" \
  --embed-file "${WGSL_DIR}/common_fullscreen.vert.wgsl@/wgsl/common_fullscreen.vert.wgsl" \
  --embed-file "${WGSL_DIR}/flat2d.frag.wgsl@/wgsl/flat2d.frag.wgsl" \
  --embed-file "${WGSL_DIR}/aa_native.comp.wgsl@/wgsl/aa_native.comp.wgsl" \
  --embed-file "${WGSL_DIR}/field_blob.vert.wgsl@/wgsl/field_blob.vert.wgsl" \
  --embed-file "${WGSL_DIR}/field_blob.frag.wgsl@/wgsl/field_blob.frag.wgsl" \
  "${WORLD_WGSL_EMBEDS[@]}" \
  "${BATTLE_WGSL_EMBEDS[@]}" \
  "${SHOWCASE_WGSL_EMBEDS[@]}" \
  -o "${WEB_DIR}/test_phase6_perf_parity.html"

echo "=== 3. Validating test_phase6_perf_parity.wasm ==="
wasm-validate "${WEB_DIR}/test_phase6_perf_parity.wasm"
ls -lh "${WEB_DIR}/test_phase6_perf_parity."*

if [ ! -f "${WEB_DIR}/ff6hd_player.html" ]; then
  echo "=== 3b. Release player missing; running build_release.sh ==="
  "${ROOT}/scripts/build_release.sh"
fi

echo "=== 4. Running Phase 6 tests (40-43) in headless Chromium ==="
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
    test_url = f"http://127.0.0.1:{port}/web/test_phase6_perf_parity.html"
    player_url = f"http://127.0.0.1:{port}/web/ff6hd_player.html"
    page_errors, player_errors = [], []

    with sync_playwright() as p:
        browser = p.chromium.launch(args=[
            "--enable-unsafe-webgpu",
            "--enable-features=Vulkan",
            "--use-angle=swiftshader-webgl",
            "--enable-unsafe-swiftshader",
            "--autoplay-policy=no-user-gesture-required",
        ])

        # Tests 40-42: zero-churn, parity/benchmarks, save-state/SRAM determinism
        page = browser.new_page(viewport={"width": 960, "height": 800})
        page.on("pageerror", lambda e: page_errors.append(str(e)))
        page.goto(test_url, wait_until="networkidle")
        page.wait_for_function(
            """() => {
                const v = document.getElementById('output')?.value || '';
                return v.includes('ALL_PHASE6_WASM_TESTS_PASSED') || v.includes('PHASE6_SUITE_DONE') || v.includes('TEST_FAIL wgpu_init') || v.includes('TEST_FAIL rom_fetch');
            }""",
            timeout=180000,
        )
        test_out = page.evaluate("() => document.getElementById('output')?.value || ''")

        # Test 43: live player E2E ROM load, mode toggles, steady-state zero churn, save/load state
        p2 = browser.new_page(viewport={"width": 960, "height": 800})
        p2.on("pageerror", lambda e: player_errors.append(str(e)))
        p2.goto(player_url, wait_until="networkidle")
        p2.wait_for_function(
            """() => {
                const st = document.getElementById('ff6-status')?.textContent || '';
                return st.includes('Ready') && !!window.__ff6PlayerStats;
            }""",
            timeout=60000,
        )

        # Load ROM bytes via the live player export (same path as drag-and-drop)
        p2.evaluate(
            """async () => {
                const r = await fetch('/work/roms/ff3_us_rev1.sfc');
                if (!r.ok) throw new Error('ROM fetch HTTP ' + r.status);
                const bytes = new Uint8Array(await r.arrayBuffer());
                const ptr = Module._malloc(bytes.length);
                HEAPU8.set(bytes, ptr);
                Module.ccall('ff6_player_load_rom_bytes', null, ['number', 'number', 'string'], [ptr, bytes.length, 'ff3_us_rev1.sfc']);
                Module._free(ptr);
            }"""
        )
        p2.wait_for_function(
            "() => window.__ff6PlayerStats && window.__ff6PlayerStats.romLoaded === true && window.__ff6PlayerStats.emuFrames >= 10",
            timeout=60000,
        )

        def wait_frames(n=5):
            start_f = p2.evaluate("() => window.__ff6PlayerStats.frames")
            p2.wait_for_function(
                "(target) => window.__ff6PlayerStats.frames >= target",
                arg=start_f + n,
                timeout=60000,
            )

        for btn in [
            "#btn-toggle-hd2d", "#btn-toggle-hd2d",
            "#btn-toggle-menu", "#btn-toggle-menu",
            "#btn-toggle-opening", "#btn-toggle-opening",
        ]:
            p2.click(btn)
            wait_frames(5)

        s1 = p2.evaluate("() => window.__ff6PlayerStats")
        wait_frames(10)
        s2 = p2.evaluate("() => window.__ff6PlayerStats")

        p2.click("#btn-save-state")
        wait_frames(5)
        p2.click("#btn-load-state")
        wait_frames(5)
        s3 = p2.evaluate("() => window.__ff6PlayerStats")

        player_status = p2.evaluate("() => document.getElementById('ff6-status')?.textContent || ''")
        browser.close()

    print("--- TEST_PHASE6_PERF_PARITY OUTPUT ---")
    print(test_out.strip())
    print("--- TEST 43 PLAYER E2E STATS ---")
    print("  before_steady:", s1)
    print("  after_steady :", s2)
    print("  after_state  :", s3)
    print("  status       :", player_status)
    print("--- TEST PAGE ERRORS ---", page_errors)
    print("--- PLAYER PAGE ERRORS ---", player_errors)

    t43_ok = (
        s1["romLoaded"]
        and s2["bindGroupCreates"] == s1["bindGroupCreates"]
        and s2["pipelineCreates"] == s1["pipelineCreates"]
        and s2["wgpuErrors"] == 0
        and s3["wgpuErrors"] == 0
        and not player_errors
    )
    if t43_ok:
        print("TEST_PASS player_e2e_live_rom_modes_and_savestate")
        if not page_errors and "ALL_PHASE6_WASM_TESTS_PASSED (3/3)" in test_out:
            print("ALL_PHASE6_TESTS_PASSED (4/4)")
    else:
        print("TEST_FAIL player_e2e_live_rom_modes_and_savestate")

    if page_errors or not t43_ok or "ALL_PHASE6_WASM_TESTS_PASSED (3/3)" not in test_out:
        sys.exit(1)
finally:
    srv.terminate()
    srv.wait(timeout=5)
EOF

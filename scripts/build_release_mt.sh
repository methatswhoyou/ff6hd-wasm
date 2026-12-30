#!/usr/bin/env bash
set -euo pipefail

# Source shell environment before strict -u (Ubuntu .bashrc references unset vars)
set +u
source "$HOME/.bashrc"
set -u

ROOT="/home/antigravity/ff6hd-wasm"
LS_DIR="${ROOT}/third_party/LakeSnes/snes"
OBJ_DIR="${ROOT}/work/obj_lakesnes_mt"
GFX_DIR="${ROOT}/src/gfx_wgpu"
PLAT_DIR="${ROOT}/src/platform"
EMU_DIR="${ROOT}/src/emu"
FF6_DIR="${ROOT}/src/ff6"
REN_DIR="${ROOT}/src/render"
APP_DIR="${ROOT}/src/app"
WGSL_DIR="${ROOT}/generated/wgsl"
GAME_DIR="${ROOT}/extracted/src/game"
WEB_DIR="${ROOT}/web"
DOCS_DIR="${ROOT}/docs"

mkdir -p "$OBJ_DIR" "$WEB_DIR" "$DOCS_DIR" "${ROOT}/work"

echo "=== 1. Compiling LakeSnes C core (-O3 -pthread, cached) ==="
LS_OBJS=()
for src in "${LS_DIR}"/*.c; do
  base="$(basename "$src" .c)"
  obj="${OBJ_DIR}/${base}.o"
  if [ ! -f "$obj" ] || [ "$src" -nt "$obj" ]; then
    emcc -std=c11 -O3 -pthread -c "$src" -o "$obj"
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

STDERR_LOG="$(mktemp)"
trap 'rm -f "$STDERR_LOG"' EXIT

echo "=== 2. Linking multithreaded release ff6hd_player_mt (-O3 -pthread -Wall -Wextra) ==="
em++ -std=c++20 -O3 -pthread -Wall -Wextra \
  "${GFX_DIR}/wgpu_formats.cpp" \
  "${GFX_DIR}/wgpu_context.cpp" \
  "${GFX_DIR}/wgpu_resources.cpp" \
  "${GFX_DIR}/wgpu_pipeline.cpp" \
  "${GFX_DIR}/wgpu_passes.cpp" \
  "${GFX_DIR}/terrain_lod_wgpu.cpp" \
  "${PLAT_DIR}/web_storage.cpp" \
  "${PLAT_DIR}/web_dialogs.cpp" \
  "${PLAT_DIR}/web_audio.cpp" \
  "${PLAT_DIR}/font_atlas.cpp" \
  "${PLAT_DIR}/web_app_loop.cpp" \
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
  "${APP_DIR}/ff6hd_player.cpp" \
  "${LS_OBJS[@]}" \
  --use-port=emdawnwebgpu \
  --use-port=sdl3 \
  --use-port=freetype \
  --use-port=zlib \
  -lidbfs.js \
  -sFORCE_FILESYSTEM=1 \
  -sPTHREAD_POOL_SIZE=2 \
  -sINITIAL_MEMORY=192MB \
  -sALLOW_MEMORY_GROWTH=0 \
  -sEXIT_RUNTIME=0 \
  -sASYNCIFY=0 \
  -sEXPORTED_FUNCTIONS=_main,_malloc,_free,_ff6_player_open_rom,_ff6_player_export_save,_ff6_player_toggle_mute,_ff6_player_save_state,_ff6_player_load_state,_ff6_player_toggle_hd2d,_ff6_player_toggle_overlay,_ff6_player_toggle_opening,_ff6_player_load_rom_bytes,_ff6_player_set_button,_ff6_player_request_bug_capture,_ff6_player_load_state_bytes,_ff6_player_open_state \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,FS,HEAPU8,UTF8ToString,stringToUTF8 \
  --shell-file "${WEB_DIR}/shell_mt.html" \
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
  -o "${WEB_DIR}/ff6hd_player_mt.html" 2>"$STDERR_LOG"

if [ -s "$STDERR_LOG" ]; then
  cat "$STDERR_LOG"
  if grep -q "warning:" "$STDERR_LOG"; then
    echo "ERROR: Compiler warnings detected in MT release build!"
    exit 1
  fi
fi

# Gate loading the pthread Wasm script behind window.crossOriginIsolated so the first
# visit (before coi-serviceworker.js reloads the tab) doesn't log a SharedArrayBuffer error.
python3 - "${WEB_DIR}/ff6hd_player_mt.html" << 'EOF'
import re, sys
path = sys.argv[1]
html = open(path, "r", encoding="utf-8").read()
guard = (
    '<script>'
    'if(window.crossOriginIsolated&&typeof SharedArrayBuffer!=="undefined"){'
    'const s=document.createElement("script");s.async=true;s.src="ff6hd_player_mt.js";document.body.appendChild(s);'
    '}else{'
    'const el=document.getElementById("ff6-status");'
    'if(el)el.textContent="Enabling cross-origin isolation for multithreading...";'
    '}'
    '</script>'
)
new_html, count = re.subn(
    r'<script\b[^>]*\bsrc=["\']?ff6hd_player_mt\.js["\']?[^>]*></script>',
    guard,
    html,
    count=1,
    flags=re.IGNORECASE,
)
if count != 1:
    raise RuntimeError("Could not find ff6hd_player_mt.js script tag in generated HTML")
open(path, "w", encoding="utf-8").write(new_html)
EOF

PRE_OPT_BYTES="$(stat -c%s "${WEB_DIR}/ff6hd_player_mt.wasm")"
echo "=== 3. Running wasm-opt -Os --strip-debug --enable-threads ==="
wasm-opt -Os --strip-debug \
  --enable-threads \
  --enable-bulk-memory \
  --enable-nontrapping-float-to-int \
  --enable-sign-ext \
  --enable-mutable-globals \
  --enable-reference-types \
  --enable-multivalue \
  --enable-simd \
  "${WEB_DIR}/ff6hd_player_mt.wasm" \
  -o "${WEB_DIR}/ff6hd_player_mt.opt.wasm"

echo "=== 4. Validating optimized threaded Wasm ==="
wasm-validate --enable-threads "${WEB_DIR}/ff6hd_player_mt.opt.wasm"
mv "${WEB_DIR}/ff6hd_player_mt.opt.wasm" "${WEB_DIR}/ff6hd_player_mt.wasm"

POST_OPT_BYTES="$(stat -c%s "${WEB_DIR}/ff6hd_player_mt.wasm")"
WASM_GZ_BYTES="$(gzip -9 -c "${WEB_DIR}/ff6hd_player_mt.wasm" | wc -c)"
JS_BYTES="$(stat -c%s "${WEB_DIR}/ff6hd_player_mt.js")"
JS_GZ_BYTES="$(gzip -9 -c "${WEB_DIR}/ff6hd_player_mt.js" | wc -c)"

echo "=== 5. Checking NO ROM embedded ==="
if grep -a -q "FINAL FANTASY 3" "${WEB_DIR}/ff6hd_player_mt.wasm"; then
  echo "ERROR: ROM signature detected in ff6hd_player_mt.wasm!"
  exit 1
fi

echo "=== 6. Staging docs/ for GitHub Pages ==="
rm -f "${DOCS_DIR}/ff6hd_player.js" "${DOCS_DIR}/ff6hd_player.wasm" "${DOCS_DIR}/ff6hd_player_mt.worker.js"
cp "${WEB_DIR}/ff6hd_player_mt.html" "${DOCS_DIR}/index.html"
cp "${WEB_DIR}/ff6hd_player_mt.js" "${DOCS_DIR}/ff6hd_player_mt.js"
cp "${WEB_DIR}/ff6hd_player_mt.wasm" "${DOCS_DIR}/ff6hd_player_mt.wasm"
if [ -f "${WEB_DIR}/ff6hd_player_mt.worker.js" ]; then
  cp "${WEB_DIR}/ff6hd_player_mt.worker.js" "${DOCS_DIR}/ff6hd_player_mt.worker.js"
fi
cp "${WEB_DIR}/coi-serviceworker.js" "${DOCS_DIR}/coi-serviceworker.js"
cp "${WEB_DIR}/player_wrapper.js" "${DOCS_DIR}/player_wrapper.js"
: > "${DOCS_DIR}/.nojekyll"
ls -lh "${DOCS_DIR}/"

echo "=== 7. Release MT artifact sizes ==="
printf "ff6hd_player_mt.wasm pre-opt : %d bytes (%.2f MiB)\n" "$PRE_OPT_BYTES" "$(awk "BEGIN{print $PRE_OPT_BYTES/1048576}")"
printf "ff6hd_player_mt.wasm post-opt: %d bytes (%.2f MiB)\n" "$POST_OPT_BYTES" "$(awk "BEGIN{print $POST_OPT_BYTES/1048576}")"
printf "ff6hd_player_mt.wasm gzip -9 : %d bytes (%.2f MiB)\n" "$WASM_GZ_BYTES" "$(awk "BEGIN{print $WASM_GZ_BYTES/1048576}")"
printf "ff6hd_player_mt.js   raw     : %d bytes (%.1f KiB)\n" "$JS_BYTES" "$(awk "BEGIN{print $JS_BYTES/1024}")"
printf "ff6hd_player_mt.js   gzip -9 : %d bytes (%.1f KiB)\n" "$JS_GZ_BYTES" "$(awk "BEGIN{print $JS_GZ_BYTES/1024}")"
echo "RELEASE_MT_BUILD_OK (0 warnings, pthreads + COI staged, no ROM embedded)"

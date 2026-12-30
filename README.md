# ff6hd-wasm — Final Fantasy VI HD-2D (WebAssembly + WebGPU)

A single-threaded Emscripten WebAssembly + Core WebGPU/WGSL port of `ff6hd` (HD-2D Final Fantasy VI renderer) paired with the LakeSnes C core. Runs directly in modern WebGPU-capable browsers with **no `COOP`/`COEP` headers required** and **no copyrighted ROM embedded**.

---

## Architecture

- **Emulator Core (`src/emu/`, `third_party/LakeSnes/snes/`)**: Single-threaded LakeSnes C core producing a packed `emu::FrameSnapshot` (VRAM, WRAM, scanline regs, CGRAM, OAM, 256×224 composite RGBA, and 48 kHz stereo PCM audio).
- **WebGPU HAL (`src/gfx_wgpu/`)**: Core WebGPU wrapper over `emdawnwebgpu` with maximum-compatibility storage texture promotions (`r16f`/`rg16f` → `rgba16float`, `rg8` → `rgba8unorm`, `r16ui` → `r32uint`), uniform ring buffers, MRT helpers, readback pool, and `TerrainLodPipeline` (compute frustum culling + 7-tier discrete LOD instanced rendering replacing GL tessellation).
- **Platform Layer (`src/platform/`)**: IDBFS persistent storage (with MEMFS fallback), browser ROM/SRM dialogs, SDL3 Web Audio stream, FreeType Japanese font atlas (`ui-japanese.ttf`), and `requestAnimationFrame` main loop.
- **FF6 Scene Extractors (`src/ff6/`)**: Scene detection (Flat2D / Field / World / Battle), TSV tile metadata & terrace elevation loader, 3D field diorama mesh builder, Mode 7 overworld LUT classifier, and battle actor/spell extraction.
- **HD-2D Renderers (`src/render/`)**: Format-keyed pipeline caches and lazily cached bind groups across all 7 renderers (verified **0 bind group / pipeline creations per frame** in steady state):
  1. `Flat2DRenderer` (`common_fullscreen.vert`, `flat2d.frag`, `aa_native.comp`)
  2. `FieldRenderer` (5-pass shadow map, MRT diorama, contact blobs, OAM billboards, DoF/ACES)
  3. `WorldRenderer` (3-pass GPU heightfield compute, `TerrainLodPipeline`, sky dome, curved terrain, water, blobs, sprites, DoF/ACES)
  4. `BattleRenderer` (8-pass shadow map, stage/actors, blobs, volumetric shafts, particles, elemental spells, frost, glow FX, ATB UI)
  5. `OpeningRenderer` (zlib grayscale SDF PNG decoder, storm clouds, forked bolts, HDR title logo)
  6. `PostPipeline` (3-level bloom pyramid, `16×16×16` 3D LUT cinema/identity grading, vignette, grain, dither)
  7. `UiOverlayRenderer` (half-res separable Gaussian blur frosted backdrop + SDF rounded rects + FreeType Japanese overlay)
- **Player App (`src/app/ff6hd_player.cpp`, `web/shell.html`)**: 8:7 (`512×448`) pixelated WebGPU canvas, toolbar buttons, drag-and-drop `.sfc`/`.smc` loader, F5/F7 IDBFS save states, live stats hook (`window.__ff6PlayerStats`), and automated SRAM persistence.

---

## Environment Setup

Source the preconfigured toolchain environment (Emscripten, Binaryen `wasm-opt`, WABT `wasm-validate`, Playwright):

```bash
source /home/antigravity/env-setup.sh
```

Build scripts automatically run `set +u; source "$HOME/.bashrc"; set -u`.

---

## Building & Testing

### Single-Threaded Release Build

```bash
./scripts/build_release.sh
```

Compiles LakeSnes C sources and `ff6hd_player` with `-O3 -Wall -Wextra` (fails on any compiler warning), runs `wasm-opt -Os --strip-debug` with standard WABT-compatible feature flags, validates with `wasm-validate`, reports raw and `gzip -9` sizes, and verifies no ROM data is embedded.

Latest single-threaded release sizes:
- `web/ff6hd_player.wasm`: `5,867,633 B` pre-opt → `5,864,071 B` post-opt (`5.59 MiB` raw / `1,490,759 B`, `1.42 MiB` gzip -9)
- `web/ff6hd_player.js`: `214,733 B` (`209.7 KiB` raw / `53,835 B`, `52.6 KiB` gzip -9)

### Multithreaded Release Build (GitHub Pages / `docs/`)

```bash
./scripts/build_release_mt.sh
```

Compiles with `-O3 -pthread -sPTHREAD_POOL_SIZE=2 -sINITIAL_MEMORY=192MB -sALLOW_MEMORY_GROWTH=0` (fixed `SharedArrayBuffer`, 0 warnings), runs `wasm-opt -Os --strip-debug --enable-threads`, validates with `wasm-validate --enable-threads`, gates script loading on `window.crossOriginIsolated`, and stages `docs/` (`index.html`, `ff6hd_player_mt.js`, `ff6hd_player_mt.wasm`, `coi-serviceworker.js`, `.nojekyll`).

- **Worker Thread (`EmuWorker`)**: Runs LakeSnes emulation (60 Hz paced), stereo PCM audio generation, and HD-2D scene/geometry/LUT preparation on a dedicated `std::thread` with a triple-buffered `EmuPacket` swap, keeping WebGPU rendering, DOM/UI, audio playback, and IDBFS on the main thread.
- **GitHub Pages COOP/COEP**: `docs/coi-serviceworker.js` intercepts same-origin fetches to inject `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, and `Cross-Origin-Resource-Policy: same-origin` (reloading once on first visit to enable `SharedArrayBuffer`).

Latest multithreaded release sizes:
- `docs/ff6hd_player_mt.wasm`: `5,899,690 B` pre-opt → `5,896,092 B` post-opt (`5.62 MiB` raw / `1,505,197 B`, `1.44 MiB` gzip -9)
- `docs/ff6hd_player_mt.js`: `257,218 B` (`251.2 KiB` raw / `61,296 B`, `59.9 KiB` gzip -9)

### Full Regression Suite (43/43 Tests)

```bash
./scripts/run_all_tests.sh
```

Runs all 10 stages in headless Chromium (SwiftShader WebGPU):
1. Phase 2 — WebGPU HAL (Tests 1–6)
2. Phase 3 — Shader Pipeline & Compute LOD (Tests 7–9)
3. Phase 4 — Platform Services (Tests 10–14)
4. Phase 5A — LakeSnes Core & Flat2D (Tests 15–19)
5. Phase 5B — Field & Towns HD-2D (Tests 20–24)
6. Phase 5C — World Map Compute-LOD HD-2D (Tests 25–29)
7. Phase 5D — Battle HD-2D & VFX (Tests 30–34)
8. Phase 5E — Opening, Post & UI Overlay (Tests 35–39)
9. Release Build (`build_release.sh`, 0 warnings)
10. Phase 6 — Zero-Churn, Parity, Benchmarks & Live Player E2E (Tests 40–43)

---

## Serving Locally

Because this build is single-threaded (no `SharedArrayBuffer` / pthreads), any static HTTP server works without special headers:

```bash
python3 -m http.server 8080 --directory web
```

Open `http://localhost:8080/ff6hd_player.html` in a WebGPU-enabled browser (Chrome/Edge 113+, Safari Technology Preview, or Firefox Nightly with WebGPU enabled).

> **Note:** For tests in `scripts/build_and_test_phase*.sh`, the test server serves from the repository root so tests can fetch `/work/roms/ff3_us_rev1.sfc` externally without embedding the ROM.

### Optional COOP/COEP Headers (for Future Pthreads Builds)

If you later compile with `-pthread` / `SharedArrayBuffer`, serve the `web/` directory with:

```python
from http.server import HTTPServer, SimpleHTTPRequestHandler
from functools import partial

class CoiHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()

HTTPServer(("127.0.0.1", 8080), partial(CoiHandler, directory="web")).serve_forever()
```

---

## Controls & Features

| Input / Control | Action |
| --- | --- |
| **Arrow Keys** | D-Pad |
| **Z / X / A / S** | SNES B / A / Y / X |
| **D / C** | SNES L / R |
| **Enter / Right Shift** | Start / Select |
| **F2** or **HD-2D / 2D** button | Toggle HD-2D vs Flat 2D rendering |
| **F3 / Tab** or **Menu** button | Toggle frosted-glass FreeType menu & live status card |
| **F4** or **Opening** button | Toggle Opening Storm + SDF Title + Cinema LUT showcase |
| **F5 / F7** or **Save / Load State** | Save / load emulator state slot 0 (persisted to IDBFS) |
| **Open ROM** or **Drag & Drop** | Load a user-supplied `.sfc` / `.smc` ROM directly in the browser |
| **Export Save (.srm)** | Download battery-backed SRAM file |
| **Mute / Unmute** | Toggle SDL3 Web Audio output |

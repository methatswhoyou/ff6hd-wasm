#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/antigravity/ff6hd-wasm"
cd "$ROOT"

echo "================================================================"
echo "  ff6hd-wasm Full Regression Suite (43/43 tests)"
echo "================================================================"

echo ">>> [1/10] Phase 2 — WebGPU HAL (Tests 1-6)"
./scripts/build_and_test_wgpu.sh

echo ">>> [2/10] Phase 3 — Shader Pipeline & Compute LOD (Tests 7-9)"
./scripts/build_and_test_phase3.sh

echo ">>> [3/10] Phase 4 — Platform Services (Tests 10-14)"
./scripts/build_and_test_phase4.sh

echo ">>> [4/10] Phase 5A — LakeSnes Core & Flat2D (Tests 15-19)"
./scripts/build_and_test_phase5a.sh

echo ">>> [5/10] Phase 5B — Field & Towns HD-2D (Tests 20-24)"
./scripts/build_and_test_phase5b.sh

echo ">>> [6/10] Phase 5C — World Map Compute-LOD HD-2D (Tests 25-29)"
./scripts/build_and_test_phase5c.sh

echo ">>> [7/10] Phase 5D — Battle HD-2D & VFX (Tests 30-34)"
./scripts/build_and_test_phase5d.sh

echo ">>> [8/10] Phase 5E — Opening, Post & UI Overlay (Tests 35-39)"
./scripts/build_and_test_phase5e.sh

echo ">>> [9/10] Release Build (-O3 + wasm-opt -Os, 0 warnings)"
./scripts/build_release.sh

echo ">>> [10/10] Phase 6 — Perf, Zero-Churn, Parity & Live E2E (Tests 40-43)"
./scripts/build_and_test_phase6.sh

echo "================================================================"
echo "ALL_REGRESSION_TESTS_PASSED (43/43)"
echo "================================================================"

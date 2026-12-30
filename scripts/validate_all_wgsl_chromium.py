#!/usr/bin/env python3
"""Validate all 269 generated WGSL shaders + 3 custom WGSL shaders in headless Chromium (Tint)."""
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path("/home/antigravity/ff6hd-wasm")
GEN_WGSL = ROOT / "generated" / "wgsl"
CUSTOM_WGSL = ROOT / "src" / "gfx_wgpu" / "shaders_custom"
OUT_JSON = ROOT / "analysis" / "chromium_wgsl_validation.json"


def main() -> None:
    files = sorted(
        [f"/generated/wgsl/{p.name}" for p in GEN_WGSL.glob("*.wgsl")]
        + [f"/src/gfx_wgpu/shaders_custom/{p.name}" for p in CUSTOM_WGSL.glob("*.wgsl")]
    )
    print(f"Validating {len(files)} WGSL shaders in headless Chromium WebGPU...")

    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()

    srv = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", str(ROOT)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(0.4)
        url = f"http://127.0.0.1:{port}/generated/shader_manifest.json"
        with sync_playwright() as p:
            browser = p.chromium.launch(args=[
                "--enable-unsafe-webgpu",
                "--enable-features=Vulkan",
                "--use-angle=swiftshader-webgl",
                "--enable-unsafe-swiftshader",
            ])
            page = browser.new_page()
            page.goto(url, wait_until="networkidle")
            result = page.evaluate(
                """async (paths) => {
                    if (!navigator.gpu) {
                        return { error: "navigator.gpu unavailable" };
                    }
                    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
                    if (!adapter) {
                        return { error: "requestAdapter returned null" };
                    }
                    const limits = {
                        maxSampledTexturesPerShaderStage: adapter.limits.maxSampledTexturesPerShaderStage,
                        maxSamplersPerShaderStage: adapter.limits.maxSamplersPerShaderStage,
                        maxStorageTexturesPerShaderStage: adapter.limits.maxStorageTexturesPerShaderStage,
                        maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
                        maxColorAttachmentBytesPerSample: adapter.limits.maxColorAttachmentBytesPerSample,
                        maxColorAttachments: adapter.limits.maxColorAttachments,
                        maxBindingsPerBindGroup: adapter.limits.maxBindingsPerBindGroup,
                    };
                    const device = await adapter.requestDevice();
                    const failures = [];
                    const warnings = [];
                    let okCount = 0;

                    for (const path of paths) {
                        const resp = await fetch(path);
                        const code = await resp.text();
                        const mod = device.createShaderModule({ label: path, code });
                        const info = await mod.getCompilationInfo();
                        const errs = info.messages.filter(m => m.type === "error");
                        const warns = info.messages.filter(m => m.type === "warning");
                        if (errs.length > 0) {
                            failures.push({
                                path,
                                errors: errs.map(e => ({ line: e.lineNum, col: e.linePos, message: e.message })),
                            });
                        } else {
                            okCount++;
                        }
                        if (warns.length > 0) {
                            warnings.push({ path, count: warns.length });
                        }
                    }
                    return { total: paths.length, okCount, failures, warnings, limits };
                }""",
                files,
            )
            browser.close()

        OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
        if "error" in result:
            print("CHROMIUM WEBGPU ERROR:", result["error"])
            sys.exit(1)

        print("Adapter limits:", result["limits"])
        print(f"RESULT: {result['okCount']}/{result['total']} WGSL shaders passed Chromium Tint validation!")
        if result["failures"]:
            print(f"Failures ({len(result['failures'])}):")
            for f in result["failures"][:25]:
                msg = f["errors"][0]["message"] if f["errors"] else ""
                print(f"  FAIL {f['path']}: {msg[:180]}")
            sys.exit(1)
    finally:
        srv.terminate()
        srv.wait(timeout=5)


if __name__ == "__main__":
    main()

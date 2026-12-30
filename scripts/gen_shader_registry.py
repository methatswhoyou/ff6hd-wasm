#!/usr/bin/env python3
"""Generate C++20 shader reflection registry (src/gfx_wgpu/shader_registry.{hpp,cpp})
from generated/shader_manifest.json.
"""
import json
from pathlib import Path

ROOT = Path("/home/antigravity/ff6hd-wasm")
MANIFEST = ROOT / "generated" / "shader_manifest.json"
OUT_HPP = ROOT / "src" / "gfx_wgpu" / "shader_registry.hpp"
OUT_CPP = ROOT / "src" / "gfx_wgpu" / "shader_registry.cpp"


def c_str(s: str) -> str:
    return json.dumps(s)


def sanitize(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    shaders = sorted(manifest["shaders"], key=lambda s: s["shader"])

    hpp = """#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>

#include "wgpu_pipeline.hpp"

namespace gfx_wgpu {

enum class BindingKind : uint8_t {
    UniformBuffer,
    StorageBuffer,
    Texture,
    Sampler,
    ComparisonSampler,
    StorageTexture,
};

struct UniformFieldEntry {
    const char* name;
    uint32_t offset;
    uint32_t size;
};

struct BindingReflection {
    const char* name;
    uint32_t group;
    uint32_t binding;
    int32_t glOriginalBinding;
    BindingKind kind;
    const char* detail;
};

struct ShaderReflection {
    const char* name;
    const char* stage;
    const char* wgslPath;
    uint32_t uniformBlockSize;
    const UniformFieldEntry* uniforms;
    uint32_t uniformCount;
    const BindingReflection* bindings;
    uint32_t bindingCount;
};

const ShaderReflection* findShaderReflection(const char* name);
const ShaderReflection* allShaderReflections(uint32_t* outCount);
uint32_t shaderRegistryCount();

// Converts a ShaderReflection's flat uniform table into the map expected by ShaderProgram::setUniformReflection.
std::unordered_map<std::string, UniformField> buildUniformFieldMap(const ShaderReflection& refl);

}  // namespace gfx_wgpu
"""
    OUT_HPP.write_text(hpp)

    lines = [
        '#include "shader_registry.hpp"',
        "",
        "#include <algorithm>",
        "#include <cstring>",
        "",
        "namespace gfx_wgpu {",
        "",
        "namespace {",
        "",
    ]

    for s in shaders:
        ident = sanitize(s["shader"])
        uniforms = s.get("uniforms", [])
        if uniforms:
            lines.append(f"constexpr UniformFieldEntry kUniforms_{ident}[] = {{")
            for u in uniforms:
                lines.append(f"    {{{c_str(u['name'])}, {u['offset']}u, {u['size']}u}},")
            lines.append("};")
        bindings = s.get("bindings", [])
        if bindings:
            lines.append(f"constexpr BindingReflection kBindings_{ident}[] = {{")
            for b in bindings:
                lines.append(
                    f"    {{{c_str(b['name'])}, {b['group']}u, {b['binding']}u, {b['gl_original_binding']}, "
                    f"BindingKind::{b['kind']}, {c_str(b.get('detail', ''))}}},"
                )
            lines.append("};")

    lines.append("")
    lines.append("constexpr ShaderReflection kRegistry[] = {")
    for s in shaders:
        ident = sanitize(s["shader"])
        uniforms = s.get("uniforms", [])
        bindings = s.get("bindings", [])
        u_ptr = f"kUniforms_{ident}" if uniforms else "nullptr"
        b_ptr = f"kBindings_{ident}" if bindings else "nullptr"
        lines.append(
            f"    {{{c_str(s['shader'])}, {c_str(s['stage'])}, {c_str(s['wgsl_file'])}, "
            f"{s['uniform_block_size']}u, {u_ptr}, {len(uniforms)}u, {b_ptr}, {len(bindings)}u}},"
        )
    lines += [
        "};",
        "",
        "constexpr uint32_t kRegistryCount = static_cast<uint32_t>(sizeof(kRegistry) / sizeof(kRegistry[0]));",
        "",
        "}  // namespace",
        "",
        "const ShaderReflection* findShaderReflection(const char* name) {",
        "    if (!name) return nullptr;",
        "    uint32_t lo = 0, hi = kRegistryCount;",
        "    while (lo < hi) {",
        "        uint32_t mid = lo + (hi - lo) / 2;",
        "        int cmp = std::strcmp(kRegistry[mid].name, name);",
        "        if (cmp == 0) return &kRegistry[mid];",
        "        if (cmp < 0) lo = mid + 1;",
        "        else hi = mid;",
        "    }",
        "    return nullptr;",
        "}",
        "",
        "const ShaderReflection* allShaderReflections(uint32_t* outCount) {",
        "    if (outCount) *outCount = kRegistryCount;",
        "    return kRegistry;",
        "}",
        "",
        "uint32_t shaderRegistryCount() {",
        "    return kRegistryCount;",
        "}",
        "",
        "std::unordered_map<std::string, UniformField> buildUniformFieldMap(const ShaderReflection& refl) {",
        "    std::unordered_map<std::string, UniformField> out;",
        "    out.reserve(refl.uniformCount);",
        "    for (uint32_t i = 0; i < refl.uniformCount; ++i) {",
        "        out.emplace(refl.uniforms[i].name, UniformField{refl.uniforms[i].offset, refl.uniforms[i].size});",
        "    }",
        "    return out;",
        "}",
        "",
        "}  // namespace gfx_wgpu",
        "",
    ]

    OUT_CPP.write_text("\n".join(lines))
    print(f"Generated {OUT_HPP} and {OUT_CPP} ({len(shaders)} shaders, {OUT_CPP.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()

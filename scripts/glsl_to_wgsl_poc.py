#!/usr/bin/env python3
"""Proof-of-concept GLSL 450 -> SPIR-V -> WGSL translator for extracted ff6hd shaders.

Demonstrates:
  1. Recursive #include resolution from extracted/shaders/
  2. Prepending #version 450 core
  3. Packing loose non-opaque `uniform` declarations into a std140/Vulkan UBO block
  4. Compiling to SPIR-V with glslangValidator (--auto-map-bindings --auto-map-locations)
  5. Validating SPIR-V with spirv-val
  6. Translating + validating WGSL with naga
"""
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path("/home/antigravity/ff6hd-wasm")
SHADERS_DIR = ROOT / "extracted" / "shaders"
OUT_DIR = ROOT / "analysis" / "wgsl_poc"

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"\s*$', re.M)
# Match single loose uniform declarations (non-opaque: excludes sampler*, image*, and uniform blocks `{`)
LOOSE_UNIFORM_RE = re.compile(
    r'^(?!.*\{)(?:layout\s*\([^)]*\)\s*)?(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*uniform\s+(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*([A-Za-z_][A-Za-z0-9_]*)\s+([^;\n]+);\s*$',
    re.M,
)


def resolve_includes(rel_path: str, seen: set[str] | None = None) -> str:
    if seen is None:
        seen = set()
    if rel_path in seen:
        return ""
    seen.add(rel_path)
    full = SHADERS_DIR / rel_path
    src = full.read_text(encoding="utf-8")

    def repl(m: re.Match[str]) -> str:
        inc = m.group(1)
        return f"// --- begin include {inc} ---\n" + resolve_includes(inc, seen) + f"\n// --- end include {inc} ---\n"

    return INCLUDE_RE.sub(repl, src)


def pack_loose_uniforms(src: str, ubo_binding: int = 15) -> tuple[str, list[str]]:
    members: list[str] = []
    defines: list[str] = []

    def repl(m: re.Match[str]) -> str:
        utype, decl = m.group(1), m.group(2).strip()
        if "sampler" in utype or "image" in utype:
            return m.group(0)
        for part in decl.split(","):
            part = part.strip()
            part = re.sub(r'\s*=.*$', '', part).strip()
            if part:
                members.append(f"  {utype} {part};")
        return f"// [packed into Uniforms] {m.group(0)}"

    transformed = LOOSE_UNIFORM_RE.sub(repl, src)
    if members:
        # Hoist `#define` object-like numeric constants so array sizes inside FF6Uniforms resolve
        out_lines = []
        for line in transformed.splitlines(keepends=True):
            if re.match(r'^\s*#\s*define\s+[A-Za-z_][A-Za-z0-9_]*\s+[0-9]+', line):
                defines.append(line)
                out_lines.append("// [hoisted define] " + line)
            else:
                out_lines.append(line)

        ubo_block = (
            "".join(defines)
            + f"\nlayout(set = 0, binding = {ubo_binding}) uniform FF6Uniforms {{\n"
            + "\n".join(members)
            + "\n};\n"
        )
        insert_idx = 0
        for i, line in enumerate(out_lines):
            if line.lstrip().startswith("#version"):
                insert_idx = i + 1
                break
        out_lines.insert(insert_idx, ubo_block)
        transformed = "".join(out_lines)
    return transformed, members


def assign_missing_bindings(src: str) -> str:
    """Assign explicit Vulkan set=0, binding=N to any sampler/image lacking a binding qualifier."""
    used = {int(b) for b in re.findall(r'\bbinding\s*=\s*(\d+)', src)}
    next_b = 0

    def alloc_binding() -> int:
        nonlocal next_b
        while next_b in used:
            next_b += 1
        used.add(next_b)
        return next_b

    pat = re.compile(
        r'^(layout\s*\(([^)]*)\)\s*)?((?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*uniform\s+(?:[ui]?sampler[A-Za-z0-9_]*|[ui]?image[A-Za-z0-9_]*)\s+[^;\n]+;)',
        re.M,
    )

    def repl(m: re.Match[str]) -> str:
        layout_full, layout_inner, rest = m.group(1), m.group(2), m.group(3)
        if layout_inner is not None:
            if "binding" in layout_inner:
                if "set" in layout_inner:
                    return m.group(0)
                return f"layout(set = 0, {layout_inner}) {rest}"
            return f"layout(set = 0, binding = {alloc_binding()}, {layout_inner}) {rest}"
        return f"layout(set = 0, binding = {alloc_binding()}) {rest}"

    return pat.sub(repl, src)


def rewrite_samplerless_utextures(src: str) -> str:
    """Convert combined usampler2D/usampler2DArray/isampler2D used only via texelFetch/textureSize into separate textures."""
    needs_ext = False
    for pat, repl in [
        (r'\busampler2DArray\b', 'utexture2DArray'),
        (r'\busampler2D\b', 'utexture2D'),
        (r'\bisampler2D\b', 'itexture2D'),
    ]:
        if re.search(pat, src):
            src = re.sub(pat, repl, src)
            needs_ext = True
    if needs_ext:
        lines = src.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.lstrip().startswith("#version"):
                lines.insert(i + 1, "#extension GL_EXT_samplerless_texture_functions : enable\n")
                break
        src = "".join(lines)
    return src


def translate_shader(rel_path: str, stage: str, ubo_binding: int = 15) -> dict:
    expanded = resolve_includes(rel_path)
    src = "#version 450 core\n" + expanded
    src, members = pack_loose_uniforms(src, ubo_binding=ubo_binding)
    src = assign_missing_bindings(src)
    src = rewrite_samplerless_utextures(src)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = rel_path.replace("/", "_")
    out_wgsl = OUT_DIR / f"{stem}.wgsl"

    with tempfile.TemporaryDirectory() as td:
        glsl_path = Path(td) / f"{stem}.{stage}"
        spv_path = Path(td) / f"{stem}.spv"
        glsl_path.write_text(src, encoding="utf-8")

        subprocess.run(
            [
                "glslangValidator",
                "-V",
                "--auto-map-locations",
                "--auto-map-bindings",
                "-S",
                stage,
                str(glsl_path),
                "-o",
                str(spv_path),
            ],
            check=True,
        )
        subprocess.run(["spirv-val", str(spv_path)], check=True)
        subprocess.run(["naga", str(spv_path), str(out_wgsl)], check=True)

    return {
        "shader": rel_path,
        "stage": stage,
        "packed_uniforms": len(members),
        "wgsl_path": str(out_wgsl),
        "wgsl_bytes": out_wgsl.stat().st_size,
    }


def main() -> None:
    targets = [
        ("battle/card.vert", "vert"),
        ("battle/blob.frag", "frag"),
        ("aa/native.comp", "comp"),
    ]
    for rel, stage in targets:
        res = translate_shader(rel, stage)
        print(f"OK {rel} ({stage}): packed={res['packed_uniforms']} uniforms -> {res['wgsl_bytes']} bytes WGSL ({res['wgsl_path']})")


if __name__ == "__main__":
    main()

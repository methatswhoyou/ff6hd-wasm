#!/usr/bin/env python3
"""Batch GLSL 450 -> SPIR-V -> WGSL compiler for all 269 non-tessellation ff6hd shader entrypoints.

Pipeline per shader:
  1. Preprocess with `cpp -P -undef -nostdinc` (expands #include, #ifdef, MAX_LIGHTS, AA_* defaults).
  2. Promote non-core storage image formats for maximum WebGPU compatibility:
       r16f  -> rgba16f  (rgba16float)
       rg16f -> rgba16f  (rgba16float)
       rg8   -> rgba8    (rgba8unorm)
       r16ui -> r32ui    (r32uint)
  3. Collect loose non-opaque `uniform` declarations into a single `std140` UBO block `FF6Uniforms`.
  4. Split combined samplers (`sampler2D`, `sampler2DShadow`, `sampler2DArray`, `sampler3D`,
     `usampler2D`, `usampler2DArray`, `isampler2D`, `samplerCube`) into separated WebGPU/Vulkan
     `texture*` + `sampler` / `samplerShadow` declarations, rewriting call sites with
     `sampler2D(tex, tex_samp)` (while leaving `texelFetch`/`textureSize` samplerless via
     `GL_EXT_samplerless_texture_functions`).
  5. Assign collision-free `@group(0) @binding(0..N)` slots across all resources while preserving
     original OpenGL binding numbers in `generated/shader_manifest.json`.
  6. In `.vert` shaders, remap OpenGL NDC `z in [-1, 1]` -> WebGPU `z in [0, 1]`.
  7. Compile with `glslangValidator -V --auto-map-locations`, validate with `spirv-val`,
     extract exact `std140` `FF6Uniforms` member offsets from `spirv-dis`,
     and translate + validate WGSL with `naga`.
"""
import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path("/home/antigravity/ff6hd-wasm")
SHADERS_DIR = ROOT / "extracted" / "shaders"
OUT_WGSL_DIR = ROOT / "generated" / "wgsl"
OUT_MANIFEST = ROOT / "generated" / "shader_manifest.json"
PROGS_JSON = ROOT / "analysis" / "shader_programs.json"

DEFAULT_DEFINES = {
    "AA_TEXTURE": "0",
    "AA_MIPS": "0",
    "AA_CUTOUT": "0",
    "AA_SAMPLES": "0",
}

# Variant shaders whose source unconditionally references uniforms/helpers guarded by a feature macro.
PER_SHADER_DEFINES: dict[str, dict[str, str]] = {
    "field/air_motes.vert": {"FIELD_AIR_LIVE": "1"},
    "field/geom.frag": {"FIELD_FIX_RIM_VOID": "1"},
    "field/town_geom.frag": {"TOWN": "1", "CATALOGUE_ART": "1"},
    "field/opera_geom.frag": {"CATALOGUE_ART": "1", "OPERA_NATIVE_SCENE": "1", "TOWN": "1"},
    "field/opera_shadow.frag": {"CATALOGUE_ART": "1", "OPERA_NATIVE_SCENE": "1"},
}

STORAGE_FMT_PROMOTE = {
    "r16f": ("rgba16f", "rgba16float"),
    "rg16f": ("rgba16f", "rgba16float"),
    "rg8": ("rgba8", "rgba8unorm"),
    "r16ui": ("r32ui", "r32uint"),
}

SAMPLER_TO_TEX = {
    "sampler2D": ("texture2D", "sampler", "Texture2D"),
    "sampler2DShadow": ("texture2D", "samplerShadow", "DepthTexture2D"),
    "sampler2DArray": ("texture2DArray", "sampler", "Texture2DArray"),
    "sampler2DArrayShadow": ("texture2DArray", "samplerShadow", "DepthTexture2DArray"),
    "sampler3D": ("texture3D", "sampler", "Texture3D"),
    "samplerCube": ("textureCube", "sampler", "TextureCube"),
    "usampler2D": ("utexture2D", None, "UTexture2D"),
    "usampler2DArray": ("utexture2DArray", None, "UTexture2DArray"),
    "isampler2D": ("itexture2D", None, "ITexture2D"),
    "sampler2DMS": ("texture2DMS", None, "Texture2DMS"),
    "sampler1D": ("texture1D", "sampler", "Texture1D"),
}

STORAGE_WGSL_FMT = {
    "rgba16f": "rgba16float",
    "rgba32f": "rgba32float",
    "rgba8": "rgba8unorm",
    "rg32f": "rg32float",
    "r32f": "r32float",
    "r32ui": "r32uint",
    "r32i": "r32sint",
    "rgba32ui": "rgba32uint",
    "rgba32i": "rgba32sint",
    "rgba16ui": "rgba16uint",
    "rgba16i": "rgba16sint",
    "rgba8ui": "rgba8uint",
    "rgba8i": "rgba8sint",
}


def run_cpp(rel_path: str, defines: dict[str, str]) -> str:
    full = SHADERS_DIR / rel_path
    cmd = ["cpp", "-P", "-undef", "-nostdinc", "-I", str(SHADERS_DIR)]
    for k, v in defines.items():
        cmd.append(f"-D{k}={v}")
    cmd.append(str(full))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"cpp failed: {p.stderr.strip()}")
    return p.stdout


def extract_gl_binding(layout_str: str | None) -> int:
    if not layout_str:
        return -1
    m = re.search(r"\bbinding\s*=\s*(\d+)", layout_str)
    return int(m.group(1)) if m else -1


def strip_binding_set(layout_str: str | None) -> str:
    if not layout_str:
        return ""
    parts = [p.strip() for p in layout_str.split(",") if p.strip()]
    kept = [p for p in parts if not re.match(r"^(?:binding|set)\s*=", p)]
    return ", ".join(kept)


def promote_storage_format(layout_str: str, promotions: list[dict], var_name: str) -> tuple[str, str]:
    orig_fmt = ""
    final_fmt = ""
    for gl_fmt, (new_gl, _new_wgsl) in STORAGE_FMT_PROMOTE.items():
        if re.search(rf"\b{gl_fmt}\b", layout_str):
            layout_str = re.sub(rf"\b{gl_fmt}\b", new_gl, layout_str)
            orig_fmt = gl_fmt
            final_fmt = new_gl
            promotions.append({"var": var_name, "from": gl_fmt, "to": new_gl})
            break
    if not final_fmt:
        for gl_fmt in STORAGE_WGSL_FMT:
            if re.search(rf"\b{gl_fmt}\b", layout_str):
                final_fmt = gl_fmt
                break
    return layout_str, final_fmt


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def collect_declared_consts(src: str) -> list[str]:
    """Extract top-level const scalar declarations (used as array bounds inside FF6Uniforms)."""
    consts = []
    depth = 0
    for line in src.splitlines():
        opens = line.count("{")
        closes = line.count("}")
        if depth == 0 and re.match(r"^\s*const\s+(?:int|uint|float|bool)\s+[A-Za-z_][A-Za-z0-9_]*\s*=.*;\s*$", line):
            consts.append(line)
        depth += opens - closes
    return consts


def preprocess_and_rewrite(
    rel_path: str, stage: str, defines: dict[str, str]
) -> tuple[str, list[dict], list[dict], dict[str, str]]:
    """Return (rewritten_glsl, bindings_meta, promotions, sampler_types)."""
    raw = run_cpp(rel_path, defines)
    src = strip_comments(raw)

    # Pass 0: normalize GLSL 450 desktop-only constructs for Vulkan/WGSL
    # - Split multiple declarations packed on a single line (safe outside for() headers)
    src = re.sub(
        r";[ \t]*(?=(?:layout\s*\(|uniform\b|in\b|out\b|flat\b|noperspective\b|smooth\b|readonly\b|writeonly\b|coherent\b|volatile\b|restrict\b))",
        ";\n",
        src,
    )
    # - OpenGL -> Vulkan vertex/instance builtin names
    src = re.sub(r"\bgl_VertexID\b", "gl_VertexIndex", src)
    src = re.sub(r"\bgl_InstanceID\b", "gl_InstanceIndex", src)
    # - Drop desktop-only gl_PointSize and gl_SampleMask writes (use empty block so `if (...) {} else` stays valid)
    src = re.sub(r"\bgl_PointSize\s*=[^;]+;", "{}", src)
    src = re.sub(r"\bgl_SampleMask\s*\[\s*0\s*\]\s*=[^;]+;", "{}", src)
    # - WGSL storage buffers only support read or read_write (never write_only)
    src = re.sub(r"\bwriteonly\s+buffer\b", "buffer", src)
    # - Unroll uStageFxShadow[3] in battle/stage_light.glsl to avoid naga panic on BindingArray<DepthTexture>
    if "uStageFxShadow[3]" in src:
        src = src.replace(
            "uniform sampler2DShadow uStageFxShadow[3];",
            "uniform sampler2DShadow uStageFxShadow0;\nuniform sampler2DShadow uStageFxShadow1;\nuniform sampler2DShadow uStageFxShadow2;",
        )
        src = src.replace(
            "sum+=texture(uStageFxShadow[i],vec3(q.xy+vec2(x,y)*1.25/512.0,q.z-0.00010));",
            "{ vec3 _sc=vec3(q.xy+vec2(x,y)*1.25/512.0,q.z-0.00010); sum += (i==0)?texture(uStageFxShadow0,_sc):((i==1)?texture(uStageFxShadow1,_sc):texture(uStageFxShadow2,_sc)); }",
        )
    # - Unroll opening sampler arrays to avoid non-standard WGSL `enable wgpu_binding_array;` rejected by Chromium Tint
    if "uMoonShadow[2]" in src:
        src = src.replace(
            "uniform sampler2D uMoonShadow[2];",
            "uniform sampler2D uMoonShadow0;\nuniform sampler2D uMoonShadow1;",
        )
        src = src.replace(
            "texture(uMoonShadow[i],tap).r",
            "((i==0)?texture(uMoonShadow0,tap).r:texture(uMoonShadow1,tap).r)",
        )
    if "uLampShadows[3]" in src:
        src = src.replace(
            "uniform sampler2D uLampShadows[3];",
            "uniform sampler2D uLampShadows0;\nuniform sampler2D uLampShadows1;\nuniform sampler2D uLampShadows2;",
        )
        src = src.replace(
            "texture(uLampShadows[i],tap).r",
            "((i==0)?texture(uLampShadows0,tap).r:((i==1)?texture(uLampShadows1,tap).r:texture(uLampShadows2,tap).r))",
        )
    if "uCloudPeak[3]" in src:
        src = src.replace(
            "uniform sampler2D uCloudPeak[3];",
            "uniform sampler2D uCloudPeak0;\nuniform sampler2D uCloudPeak1;\nuniform sampler2D uCloudPeak2;",
        )
        src = src.replace(
            "textureLod(uCloudPeak[j],vec2(local+.84,uv.y),0.).rgb",
            "((j==0)?textureLod(uCloudPeak0,vec2(local+.84,uv.y),0.).rgb:((j==1)?textureLod(uCloudPeak1,vec2(local+.84,uv.y),0.).rgb:textureLod(uCloudPeak2,vec2(local+.84,uv.y),0.).rgb))",
        )
        src = src.replace(
            "textureLod(uCloudPeak[j],vec2(local,uv.y),0.).rgb",
            "((j==0)?textureLod(uCloudPeak0,vec2(local,uv.y),0.).rgb:((j==1)?textureLod(uCloudPeak1,vec2(local,uv.y),0.).rgb:textureLod(uCloudPeak2,vec2(local,uv.y),0.).rgb))",
        )
    if "uCloudEmission[3]" in src:
        src = src.replace(
            "uniform sampler2D uCloudEmission[3];",
            "uniform sampler2D uCloudEmission0;\nuniform sampler2D uCloudEmission1;\nuniform sampler2D uCloudEmission2;",
        )
        src = src.replace("uCloudEmission[0]", "uCloudEmission0")
        src = src.replace("uCloudEmission[1]", "uCloudEmission1")
        src = src.replace("uCloudEmission[2]", "uCloudEmission2")
    # - Avoid naga v31 bug lowering OpSMod(ivec2/ivec3, ivec2/int) via floor() / i64 multiply
    src = src.replace(
        "return uvec3((c % period + period) % period);",
        "ivec3 _r = c - (c / period) * period; ivec3 _w = _r + period; return uvec3(_w - (_w / period) * period);",
    )
    need_wmod = False
    _wmod_pat = re.compile(r"\(\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*%\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*\+\s*\2\s*\)\s*%\s*\2")
    if _wmod_pat.search(src):
        src = _wmod_pat.sub(r"_ff6_wmod(\1, \2)", src)
        need_wmod = True
    for old_expr, new_expr in [
        ("((p % size) + size) % size", "_ff6_wmod(p, size)"),
        ("(p%size+size)%size", "_ff6_wmod(p, size)"),
        ("(p%period+period)%period", "_ff6_wmod(p, period)"),
        ("(p%8+8)%8", "_ff6_wmod(p, 8)"),
        ("(p%16+16)%16", "_ff6_wmod(p, 16)"),
        ("(ivec2(floor(uv))%sz+sz)%sz", "_ff6_wmod(ivec2(floor(uv)), sz)"),
        ("(ivec2(floor(vUv))%16+16)%16", "_ff6_wmod(ivec2(floor(vUv)), 16)"),
        ("(tile%256+256)%256", "_ff6_wmod(tile, 256)"),
    ]:
        if old_expr in src:
            src = src.replace(old_expr, new_expr)
            need_wmod = True
    # - WGSL omits guaranteed IsNan/IsInf; !(dot(T, T) < 1e30) catches both NaN and Inf safely.
    src = src.replace("any(isnan(T)) || any(isinf(T))", "!(dot(T, T) < 1e30)")
    # - Avoid naga v31 bug typing SPIR-V FindILsb(uint) as uint instead of int
    if "findLSB(" in src:
        src = re.sub(r"\bfindLSB\s*\(\s*([^)]+)\)", r"_ff6_lsb(\1)", src)
        src = (
            "int _ff6_lsb(uint x) { if (x == 0u) return -1; int n = 0; "
            "if ((x & 0xFFFFu) == 0u) { n += 16; x >>= 16u; } "
            "if ((x & 0xFFu) == 0u) { n += 8; x >>= 8u; } "
            "if ((x & 0xFu) == 0u) { n += 4; x >>= 4u; } "
            "if ((x & 0x3u) == 0u) { n += 2; x >>= 2u; } "
            "if ((x & 0x1u) == 0u) { n += 1; } return n; }\n"
            + src
        )
    # - Rewrite texture(uArmorPixels, uv) on usampler2D -> exact nearest texelFetch
    src = re.sub(
        r"\btexture\s*\(\s*uArmorPixels\s*,\s*([^)]+)\)",
        r"texelFetch(uArmorPixels, clamp(ivec2(floor((\1) * vec2(textureSize(uArmorPixels, 0)))), ivec2(0), textureSize(uArmorPixels, 0) - 1), 0)",
        src,
    )
    # - Provide TK_* + stub tileKind when ending_flight.frag includes world/water.glsl without world/world.glsl
    if rel_path == "cinematic/ending_flight.frag" and "uint tileKind(" not in src:
        src = (
            "const uint TK_GROUND=0u, TK_WATER=1u, TK_MOUNTAIN=2u, TK_FOREST=3u, "
            "TK_TREES=4u, TK_STRUCTURE=5u, TK_BRIDGE=6u, TK_WATERFALL=7u;\n"
            "uint tileKind(uint t) { return 0u; }\n"
            + src
        )
    # - Rewrite the 3 helper functions that take sampler2D/sampler3D params BEFORE sampler splitting
    if "treePaintFetch(sampler2D mask" in src:
        src = src.replace("vec4 treePaintFetch(sampler2D mask, ivec2 p)", "vec4 treePaintFetch(texture2D mask, ivec2 p)")
        src = src.replace("vec2 paintedTreeUv(vec2 uv, sampler2D mask)", "vec2 paintedTreeUv(vec2 uv, texture2D mask)")
    if "boxSample(sampler3D t," in src:
        src = src.replace("boxSample(sampler3D t,", "boxSample(texture3D t, sampler t_s,")
        src = src.replace("mixSample(sampler3D t,", "mixSample(texture3D t, sampler t_s,")
        src = re.sub(r"\btexture\s*\(\s*t\s*,", "texture(sampler3D(t, t_s),", src)
        src = re.sub(r"\btextureLod\s*\(\s*t\s*,", "textureLod(sampler3D(t, t_s),", src)
        src = re.sub(r"\bboxSample\s*\(\s*(u[A-Za-z0-9_]+)\s*,", r"boxSample(\1, \1_samp,", src)
        src = re.sub(r"\bmixSample\s*\(\s*(u[A-Za-z0-9_]+)\s*,", r"mixSample(\1, \1_samp,", src)
    if "tent(sampler2D t," in src:
        src = src.replace("tent(sampler2D t,", "tent(texture2D t, sampler t_s,")
        src = re.sub(r"\btexture\s*\(\s*t\s*,", "texture(sampler2D(t, t_s),", src)
        src = re.sub(r"\btextureLod\s*\(\s*t\s*,", "textureLod(sampler2D(t, t_s),", src)
        src = re.sub(r"\btent\s*\(\s*(u[A-Za-z0-9_]+)\s*,", r"tent(\1, \1_samp,", src)
    if need_wmod:
        src = (
            "int _ff6_wmod(int p, int s) { int r = p - (p / s) * s; int w = r + s; return w - (w / s) * s; }\n"
            "ivec2 _ff6_wmod(ivec2 p, ivec2 s) { ivec2 r = p - (p / s) * s; ivec2 w = r + s; return w - (w / s) * s; }\n"
            "ivec2 _ff6_wmod(ivec2 p, int s) { return _ff6_wmod(p, ivec2(s)); }\n"
            + src
        )

    # Track top-level declarations (brace depth 0)
    bindings: list[dict] = []
    promotions: list[dict] = []
    loose_uniforms: list[str] = []
    sampler_vars: dict[str, tuple[str, str | None, str | None, str]] = {}  # name -> (orig_stype, tex_type, samp_type, array_suffix)

    next_binding = 0
    stage_set = 1 if stage == "frag" else 0

    def alloc_binding() -> int:
        nonlocal next_binding
        b = next_binding
        next_binding += 1
        return b

    # Pass 1: rewrite UBO blocks & SSBO blocks with collision-free bindings
    def repl_block(m: re.Match[str]) -> str:
        layout_inner = m.group(1)
        quals = m.group(2) or ""
        kind = m.group(3)  # 'uniform' or 'buffer'
        block_name = m.group(4)
        gl_b = extract_gl_binding(layout_inner)
        rest_layout = strip_binding_set(layout_inner)
        wgpu_b = alloc_binding()
        new_layout = f"set = {stage_set}, binding = {wgpu_b}" + (f", {rest_layout}" if rest_layout else "")
        bindings.append({
            "name": block_name,
            "group": stage_set,
            "binding": wgpu_b,
            "gl_original_binding": gl_b,
            "kind": "UniformBuffer" if kind == "uniform" else "StorageBuffer",
            "detail": quals.strip(),
        })
        return f"layout({new_layout}) {quals}{kind} {block_name} {{"

    block_re = re.compile(
        r"layout\s*\(([^)]*)\)\s*((?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*)(uniform|buffer)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{",
    )
    src = block_re.sub(repl_block, src)

    # Pass 2: rewrite single-statement uniform declarations (loose scalars/vecs/mats, samplers, images)
    stmt_re = re.compile(
        r"^[ \t]*(?:layout\s*\(([^)]*)\)\s*)?"
        r"((?:(?:readonly|writeonly|coherent|volatile|restrict|highp|mediump|lowp)\s+)*)"
        r"uniform\s+"
        r"((?:(?:readonly|writeonly|coherent|volatile|restrict|highp|mediump|lowp)\s+)*)"
        r"([A-Za-z_][A-Za-z0-9_]*)\s+"
        r"([^;{}\n]+);\s*$",
        re.M,
    )

    hoisted_const_names: set[str] = set()
    depth = 0
    const_lines = []
    for line in src.splitlines():
        if depth == 0 and re.match(r"^\s*const\s+(?:int|uint|float|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=.*;\s*$", line):
            cm = re.match(r"^\s*const\s+(?:int|uint|float|bool)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
            if cm:
                hoisted_const_names.add(cm.group(1))
            const_lines.append(line)
        depth += line.count("{") - line.count("}")

    def repl_uniform(m: re.Match[str]) -> str:
        layout_inner = m.group(1)
        quals = ((m.group(2) or "") + " " + (m.group(3) or "")).strip()
        utype = m.group(4)
        decl = m.group(5).strip()
        gl_b = extract_gl_binding(layout_inner)

        # Storage image
        if re.match(r"^[ui]?image", utype):
            var_name = re.split(r"[\s\[=]", decl)[0]
            rest_layout = strip_binding_set(layout_inner)
            rest_layout, fmt = promote_storage_format(rest_layout, promotions, var_name)
            wgpu_b = alloc_binding()
            new_layout = f"set = {stage_set}, binding = {wgpu_b}" + (f", {rest_layout}" if rest_layout else "")
            acc = "writeonly" if "writeonly" in quals else ("readonly" if "readonly" in quals else "read_write")
            wgsl_fmt = STORAGE_WGSL_FMT.get(fmt, fmt)
            bindings.append({
                "name": var_name,
                "group": stage_set,
                "binding": wgpu_b,
                "gl_original_binding": gl_b,
                "kind": "StorageTexture",
                "detail": f"{acc}:{wgsl_fmt}",
            })
            return f"layout({new_layout}) {quals} uniform {utype} {decl};"

        # Combined sampler -> split texture + sampler (or samplerless utexture/itexture/texture2DMS)
        if utype in SAMPLER_TO_TEX:
            tex_type, samp_type, detail_kind = SAMPLER_TO_TEX[utype]
            out_decls = []
            for part in decl.split(","):
                part = part.strip()
                if not part:
                    continue
                arr_m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(\s*\[[^\]]*\])?", part)
                var_name = arr_m.group(1)
                arr_suf = arr_m.group(2) or ""
                tex_b = alloc_binding()
                out_decls.append(f"layout(set = {stage_set}, binding = {tex_b}) uniform {tex_type} {var_name}{arr_suf};")
                bindings.append({
                    "name": var_name,
                    "group": stage_set,
                    "binding": tex_b,
                    "gl_original_binding": gl_b,
                    "kind": "Texture",
                    "detail": detail_kind + arr_suf.strip(),
                })
                if samp_type is not None:
                    samp_name = f"{var_name}_samp"
                    samp_b = alloc_binding()
                    out_decls.append(f"layout(set = {stage_set}, binding = {samp_b}) uniform {samp_type} {samp_name}{arr_suf};")
                    bindings.append({
                        "name": samp_name,
                        "group": stage_set,
                        "binding": samp_b,
                        "gl_original_binding": gl_b,
                        "kind": "ComparisonSampler" if samp_type == "samplerShadow" else "Sampler",
                        "detail": samp_type + arr_suf.strip(),
                    })
                sampler_vars[var_name] = (utype, tex_type, samp_type, arr_suf)
            return "\n".join(out_decls)

        # Loose non-opaque uniform -> pack into FF6Uniforms UBO
        for part in decl.split(","):
            part = re.sub(r"\s*=.*$", "", part.strip()).strip()
            if part:
                loose_uniforms.append(f"  {utype} {part};")
        return ""

    src = stmt_re.sub(repl_uniform, src)

    # Pass 3: rewrite sampling calls for combined samplers that were split into (texture, sampler).
    for var_name, (orig_stype, _tex_type, samp_type, arr_suf) in sampler_vars.items():
        if samp_type is None:
            continue
        if arr_suf:
            def repl_arr_call(m: re.Match[str], orig=orig_stype, vn=var_name) -> str:
                fn_name, idx_expr = m.group(1), m.group(2)
                return f"{fn_name}({orig}({vn}[{idx_expr}], {vn}_samp[{idx_expr}]),"

            src = re.sub(
                rf"\b(texture|textureLod|textureGrad|textureOffset|textureGather|textureProj|textureProjLod|textureLodOffset|textureGradOffset)\s*\(\s*{re.escape(var_name)}\s*\[([^\]]+)\]\s*,",
                repl_arr_call,
                src,
            )
        else:
            def repl_call(m: re.Match[str], orig=orig_stype, vn=var_name) -> str:
                return f"{m.group(1)}({orig}({vn}, {vn}_samp),"

            src = re.sub(
                rf"\b(texture|textureLod|textureGrad|textureOffset|textureGather|textureProj|textureProjLod|textureLodOffset|textureGradOffset)\s*\(\s*{re.escape(var_name)}\s*,",
                repl_call,
                src,
            )

    # Pass 4: avoid duplicate const declarations when hoisting consts ahead of FF6Uniforms
    if loose_uniforms:
        ubo_b = alloc_binding()
        bindings.append({
            "name": "FF6Uniforms",
            "group": stage_set,
            "binding": ubo_b,
            "gl_original_binding": -1,
            "kind": "UniformBuffer",
            "detail": "FF6Uniforms",
        })
        # Remove hoisted const lines from their original locations to prevent redefinition
        if const_lines:
            const_set = set(const_lines)
            kept_lines = []
            depth = 0
            for line in src.splitlines():
                if depth == 0 and line in const_set:
                    const_set.remove(line)
                else:
                    kept_lines.append(line)
                depth += line.count("{") - line.count("}")
            src = "\n".join(kept_lines)

        ubo_block = (
            ("\n".join(const_lines) + "\n" if const_lines else "")
            + f"layout(set = {stage_set}, binding = {ubo_b}, std140) uniform FF6Uniforms {{\n"
            + "\n".join(loose_uniforms)
            + "\n};\n"
        )
    else:
        ubo_block = ""

    # Pass 5: vertex shader NDC depth [-1, 1] -> WebGPU [0, 1] remap
    if stage == "vert":
        # Rename `void main()` -> `void _ff6_orig_main()` and append wrapper
        main_re = re.compile(r"\bvoid\s+main\s*\(\s*(?:void)?\s*\)")
        if main_re.search(src):
            src = main_re.sub("void _ff6_orig_main()", src, count=1)
            src += (
                "\nvoid main() {\n"
                "  _ff6_orig_main();\n"
                "  gl_Position.z = gl_Position.z * 0.5 + gl_Position.w * 0.5;\n"
                "}\n"
            )

    header = "#version 450 core\n#extension GL_EXT_samplerless_texture_functions : enable\n"
    full_src = header + ubo_block + "\n" + src + "\n"
    return full_src, bindings, promotions, {k: v[0] for k, v in sampler_vars.items()}


def extract_uniform_offsets(spv_path: Path) -> tuple[uint := int, list[dict]]:
    dis = subprocess.check_output(["spirv-dis", str(spv_path)], text=True)
    # Find %FF6Uniforms type id
    m_tid = re.search(r'OpName\s+(%\w+)\s+"FF6Uniforms"', dis)
    if not m_tid:
        return 0, []
    tid = m_tid.group(1)

    member_names: dict[int, str] = {}
    for m in re.finditer(rf'OpMemberName\s+{re.escape(tid)}\s+(\d+)\s+"([^"]+)"', dis):
        member_names[int(m.group(1))] = m.group(2)

    member_offsets: dict[int, int] = {}
    for m in re.finditer(rf"OpMemberDecorate\s+{re.escape(tid)}\s+(\d+)\s+Offset\s+(\d+)", dis):
        member_offsets[int(m.group(1))] = int(m.group(2))

    if not member_offsets:
        return 0, []

    indices = sorted(member_offsets)
    fields = []
    max_end = 0
    for i, idx in enumerate(indices):
        off = member_offsets[idx]
        if i + 1 < len(indices):
            sz = member_offsets[indices[i + 1]] - off
        else:
            sz = 64  # safe upper bound; rounded below
        fields.append({"name": member_names.get(idx, f"field_{idx}"), "offset": off, "size": sz})
        max_end = max(max_end, off + (16 if i + 1 == len(indices) else sz))

    # Refine last member size / total block size by checking member type
    m_struct = re.search(rf"{re.escape(tid)}\s*=\s*OpTypeStruct\s+([^\n]+)", dis)
    if m_struct:
        types_list = m_struct.group(1).strip().split()
        last_idx = indices[-1]
        if last_idx < len(types_list):
            ltid = types_list[last_idx]
            # Look up type size heuristically
            def type_size(t: str) -> int:
                mt = re.search(rf"^{re.escape(t)}\s*=\s*(.+)$", dis, re.M)
                if not mt:
                    return 16
                rhs = mt.group(1).strip()
                if rhs.startswith("OpTypeFloat") or rhs.startswith("OpTypeInt") or rhs.startswith("OpTypeBool"):
                    return 4
                vm = re.match(r"OpTypeVector\s+%\w+\s+(\d+)", rhs)
                if vm:
                    return 4 * int(vm.group(1))
                mm = re.match(r"OpTypeMatrix\s+(%\w+)\s+(\d+)", rhs)
                if mm:
                    return 16 * int(mm.group(2))
                am = re.match(r"OpTypeArray\s+(%\w+)\s+(%\w+)", rhs)
                if am:
                    cm = re.search(rf"^{re.escape(am.group(2))}\s*=\s*OpConstant\s+%\w+\s+(\d+)", dis, re.M)
                    cnt = int(cm.group(1)) if cm else 1
                    stride_m = re.search(rf"OpDecorate\s+{re.escape(t)}\s+ArrayStride\s+(\d+)", dis)
                    stride = int(stride_m.group(1)) if stride_m else max(16, type_size(am.group(1)))
                    return stride * cnt
                return 16

            last_sz = type_size(ltid)
            fields[-1]["size"] = last_sz
            max_end = fields[-1]["offset"] + last_sz

    total_size = ((max_end + 15) // 16) * 16
    return total_size, fields


_UNIFORM_ARRAY_REMAP = {
    "f32": ("vec4<f32>", ".x"),
    "i32": ("vec4<i32>", ".x"),
    "u32": ("vec4<u32>", ".x"),
    "vec2<f32>": ("vec4<f32>", ".xy"),
    "vec2<i32>": ("vec4<i32>", ".xy"),
    "vec2<u32>": ("vec4<u32>", ".xy"),
}


def fix_wgsl_uniform_arrays(wgsl_text: str) -> str:
    """Promote sub-16-byte std140 array elements in struct FF6Uniforms to vec4 so strict WGSL 1.0 passes."""
    struct_m = re.search(r"(struct\s+FF6Uniforms\s*\{)(.*?)(\})", wgsl_text, re.S)
    if not struct_m:
        return wgsl_text
    var_m = re.search(r"var<uniform>\s+(\w+)\s*:\s*FF6Uniforms\s*;", wgsl_text)
    if not var_m:
        return wgsl_text
    gname = var_m.group(1)

    remapped: dict[str, str] = {}
    member_pat = re.compile(
        r"\b(\w+)(\s*:\s*array<)(f32|i32|u32|vec2<f32>|vec2<i32>|vec2<u32>)(\s*,\s*\d+>)"
    )

    def _repl_member(m: re.Match) -> str:
        fname, colon_arr, elem_ty, tail = m.groups()
        new_ty, suffix = _UNIFORM_ARRAY_REMAP[elem_ty]
        remapped[fname] = suffix
        return f"{fname}{colon_arr}{new_ty}{tail}"

    new_body = member_pat.sub(_repl_member, struct_m.group(2))
    if not remapped:
        return wgsl_text

    text = wgsl_text[: struct_m.start(2)] + new_body + wgsl_text[struct_m.end(2) :]

    # Rewrite indexed reads `<gname>.<fname>[...]` -> `<gname>.<fname>[...].x` / `.xy`.
    # Requiring `[` immediately after `fname` avoids matching prefix-sharing names like uBoltReaction.
    for fname, suffix in remapped.items():
        pat = re.compile(rf"\b{re.escape(gname)}\.{re.escape(fname)}\[")
        out_parts: list[str] = []
        pos = 0
        while True:
            hit = pat.search(text, pos)
            if not hit:
                out_parts.append(text[pos:])
                break
            open_idx = hit.end() - 1
            depth = 1
            i = open_idx + 1
            n = len(text)
            while i < n and depth > 0:
                ch = text[i]
                if ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                i += 1
            if depth != 0:
                raise RuntimeError(f"Unbalanced brackets while rewriting {gname}.{fname}[...]")
            out_parts.append(text[pos:i])
            out_parts.append(suffix)
            pos = i
        text = "".join(out_parts)

    return text


def compile_one(rel_path: str) -> dict:
    stage = Path(rel_path).suffix.lstrip(".")
    stem = rel_path.replace("/", "_")
    out_wgsl = OUT_WGSL_DIR / f"{stem}.wgsl"
    try:
        defs = dict(DEFAULT_DEFINES)
        defs.update(PER_SHADER_DEFINES.get(rel_path, {}))
        glsl_src, bindings, promotions, _samplers = preprocess_and_rewrite(rel_path, stage, defs)
        with tempfile.TemporaryDirectory() as td:
            gp = Path(td) / f"{stem}.{stage}"
            sp = Path(td) / f"{stem}.spv"
            gp.write_text(glsl_src, encoding="utf-8")

            p1 = subprocess.run(
                ["glslangValidator", "-V", "--auto-map-locations", "-S", stage, str(gp), "-o", str(sp)],
                capture_output=True,
                text=True,
            )
            if p1.returncode != 0:
                return {"shader": rel_path, "stage": stage, "ok": False, "step": "glslang", "error": (p1.stdout + p1.stderr).strip()[:600]}

            p2 = subprocess.run(["spirv-val", str(sp)], capture_output=True, text=True)
            if p2.returncode != 0:
                return {"shader": rel_path, "stage": stage, "ok": False, "step": "spirv-val", "error": (p2.stdout + p2.stderr).strip()[:600]}

            ubo_size, ubo_fields = extract_uniform_offsets(sp)

            p3 = subprocess.run(["naga", "--keep-coordinate-space", str(sp), str(out_wgsl)], capture_output=True, text=True)
            if p3.returncode != 0:
                return {"shader": rel_path, "stage": stage, "ok": False, "step": "naga", "error": (p3.stdout + p3.stderr).strip()[:600]}

            wgsl_text = out_wgsl.read_text(encoding="utf-8")
            if stage == "frag" and "diagnostic(off, derivative_uniformity);" not in wgsl_text:
                lines = wgsl_text.splitlines(keepends=True)
                insert_at = 0
                while insert_at < len(lines) and (lines[insert_at].startswith("enable ") or lines[insert_at].strip() == ""):
                    insert_at += 1
                lines.insert(insert_at, "diagnostic(off, derivative_uniformity);\n\n")
                wgsl_text = "".join(lines)

            wgsl_text = fix_wgsl_uniform_arrays(wgsl_text)
            out_wgsl.write_text(wgsl_text, encoding="utf-8")

            # Strict WGSL 1.0 round-trip validation (catches alignment/stride issues rejected by WebKit & Firefox).
            p4 = subprocess.run(["naga", str(out_wgsl)], capture_output=True, text=True)
            if p4.returncode != 0:
                return {"shader": rel_path, "stage": stage, "ok": False, "step": "naga-wgsl-validate", "error": (p4.stdout + p4.stderr).strip()[:600]}

        return {
            "shader": rel_path,
            "stage": stage,
            "ok": True,
            "wgsl_file": f"wgsl/{stem}.wgsl",
            "wgsl_bytes": out_wgsl.stat().st_size,
            "uniform_block_size": ubo_size,
            "uniforms": ubo_fields,
            "bindings": bindings,
            "promotions": promotions,
        }
    except Exception as exc:
        return {"shader": rel_path, "stage": stage, "ok": False, "step": "preprocess", "error": str(exc)[:600]}


def main() -> None:
    OUT_WGSL_DIR.mkdir(parents=True, exist_ok=True)
    entrypoints = sorted(
        p.relative_to(SHADERS_DIR).as_posix()
        for p in SHADERS_DIR.rglob("*")
        if p.is_file() and p.suffix in (".vert", ".frag", ".comp")
    )
    print(f"Compiling {len(entrypoints)} shader entrypoints with 4 workers...")

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(compile_one, entrypoints):
            results.append(res)

    ok_res = [r for r in results if r["ok"]]
    fail_res = [r for r in results if not r["ok"]]

    # Resource limit summary (compare against core WebGPU defaults)
    limit_warnings = []
    for r in ok_res:
        kinds = Counter(b["kind"] for b in r["bindings"])
        if kinds["Texture"] > 16 or kinds["Sampler"] + kinds["ComparisonSampler"] > 16 or kinds["UniformBuffer"] > 12 or kinds["StorageBuffer"] > 8 or kinds["StorageTexture"] > 4:
            limit_warnings.append({"shader": r["shader"], "counts": dict(kinds)})

    # Program pairing summary (excluding tessellation)
    progs = json.loads(PROGS_JSON.read_text())["programs"]
    non_tess_progs = [p for p in progs if not any(s["stage"] in ("tess_control", "tess_eval") for s in p["stages"])]
    by_name = {r["shader"]: r for r in results}
    paired_ok = sum(1 for p in non_tess_progs if all(by_name.get(s["shader"], {}).get("ok") for s in p["stages"]))

    manifest = {
        "total_entrypoints": len(entrypoints),
        "compiled_ok": len(ok_res),
        "failed": len(fail_res),
        "non_tess_programs_total": len(non_tess_progs),
        "non_tess_programs_all_stages_ok": paired_ok,
        "default_defines": DEFAULT_DEFINES,
        "storage_format_promotions": {k: v[1] for k, v in STORAGE_FMT_PROMOTE.items()},
        "limit_warnings": limit_warnings,
        "shaders": ok_res,
        "failures": fail_res,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"RESULT: {len(ok_res)}/{len(entrypoints)} entrypoints OK | {paired_ok}/{len(non_tess_progs)} non-tess programs OK | {len(limit_warnings)} limit warnings")
    if fail_res:
        by_step = Counter(f["step"] for f in fail_res)
        print("Failures by step:", dict(by_step))
        for f in fail_res[:25]:
            first_line = f["error"].splitlines()[0] if f["error"] else ""
            print(f"  FAIL [{f['step']}] {f['shader']}: {first_line[:160]}")
        sys.exit(1)


if __name__ == "__main__":
    main()

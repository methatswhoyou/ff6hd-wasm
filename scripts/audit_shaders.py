#!/usr/bin/env python3
"""Audit all extracted GLSL shaders and extract shader-program pairings from ff6hd."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/home/antigravity/ff6hd-wasm")
SHADERS_DIR = ROOT / "extracted" / "shaders"
BIN_PATH = ROOT / "work" / "bin" / "ff6hd"
OUT_JSON = ROOT / "analysis" / "shader_audit.json"
OUT_MD = ROOT / "analysis" / "shader_audit.md"
OUT_PROGS = ROOT / "analysis" / "shader_programs.json"

STAGE_MAP = {
    "35633": "vertex",
    "35632": "fragment",
    "37305": "compute",
    "36488": "tess_control",
    "36487": "tess_eval",
    "36313": "geometry",
}

INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
MACRO_RE = re.compile(r'^\s*#\s*(?:ifdef|ifndef)\s+([A-Za-z_][A-Za-z0-9_]*)', re.M)
DEFINED_RE = re.compile(r'\bdefined\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|\bdefined\s+([A-Za-z_][A-Za-z0-9_]*)')
UNIFORM_DECL_RE = re.compile(
    r'^(?:layout\s*\([^)]*\)\s*)?(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*uniform\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^;]+);',
    re.M,
)
IMAGE_LAYOUT_RE = re.compile(
    r'layout\s*\(([^)]*)\)\s*((?:(?:readonly|writeonly|coherent|volatile|restrict|uniform)\s+)+)([ui]?image[A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)',
)
SSBO_RE = re.compile(r'layout\s*\([^)]*\)\s*(?:(?:readonly|writeonly|coherent|volatile|restrict)\s+)*buffer\s+([A-Za-z_][A-Za-z0-9_]*)')
UBO_RE = re.compile(r'layout\s*\([^)]*\)\s*uniform\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{')
MRT_OUT_RE = re.compile(r'layout\s*\(\s*location\s*=\s*(\d+)\s*\)\s*out\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)')
BUILTIN_RE = re.compile(
    r'\b(gl_VertexID|gl_InstanceID|gl_FragCoord|gl_TessCoord|gl_PrimitiveID|gl_DrawID|'
    r'gl_GlobalInvocationID|gl_LocalInvocationID|gl_WorkGroupID|gl_LocalInvocationIndex|'
    r'gl_FragDepth|gl_PointCoord|gl_FrontFacing|gl_ClipDistance|'
    r'atomicAdd|atomicMin|atomicMax|atomicAnd|atomicOr|atomicXor|atomicExchange|atomicCompSwap|'
    r'imageAtomic[A-Za-z]+|imageLoad|imageStore|imageSize|'
    r'texelFetch|textureGather|textureQueryLod|textureSize|dFdx|dFdy|fwidth|'
    r'memoryBarrier[A-Za-z]*|barrier|groupMemoryBarrier)\b'
)
VERSION_RE = re.compile(r'^\s*#\s*version\s+.*$', re.M)
EXT_RE = re.compile(r'^\s*#\s*extension\s+.*$', re.M)


def strip_comments(src: str) -> str:
    src = re.sub(r'/\*.*?\*/', '', src, flags=re.S)
    src = re.sub(r'//[^\n]*', '', src)
    return src


def extract_programs_from_binary() -> list[dict]:
    data = BIN_PATH.read_bytes()
    # Match strings like: "2 35633 battle/stage.vert 35632 battle/stage.frag"
    pat = re.compile(rb'([1-5])((?: (?:35633|35632|37305|36488|36487|36313) [A-Za-z0-9_./-]+)+)\x00')
    seen = set()
    programs = []
    for m in pat.finditer(data):
        count = int(m.group(1))
        tokens = m.group(2).decode("ascii").strip().split()
        if len(tokens) != count * 2:
            continue
        stages = []
        ok = True
        for i in range(0, len(tokens), 2):
            enum_id, rel = tokens[i], tokens[i + 1]
            if enum_id not in STAGE_MAP:
                ok = False
                break
            stages.append({"gl_enum": int(enum_id), "stage": STAGE_MAP[enum_id], "shader": rel})
        if not ok:
            continue
        key = tuple((s["stage"], s["shader"]) for s in stages)
        if key not in seen:
            seen.add(key)
            programs.append({"stage_count": count, "stages": stages})
    programs.sort(key=lambda p: tuple(s["shader"] for s in p["stages"]))
    return programs


def main() -> None:
    files = sorted(p for p in SHADERS_DIR.rglob("*") if p.is_file())
    stage_counts: Counter[str] = Counter()
    by_dir: Counter[str] = Counter()
    includes_missing = []
    macros: Counter[str] = Counter()
    samplers: Counter[str] = Counter()
    images: list[dict] = []
    image_formats: Counter[str] = Counter()
    image_access: Counter[str] = Counter()
    ssbos: list[dict] = []
    ubos: list[dict] = []
    mrt_max_location = 0
    mrt_shaders: list[dict] = []
    builtins: Counter[str] = Counter()
    versions: Counter[str] = Counter()
    extensions: Counter[str] = Counter()
    loose_uniform_files = 0
    loose_uniform_total = 0
    entry_files = []
    include_graph: dict[str, list[str]] = {}
    stage_files: dict[str, list[str]] = defaultdict(list)

    for path in files:
        rel = path.relative_to(SHADERS_DIR).as_posix()
        ext = path.suffix.lstrip(".")
        stage_counts[ext] += 1
        top_dir = rel.split("/")[0] if "/" in rel else "(root)"
        by_dir[top_dir] += 1
        if ext in ("vert", "frag", "comp", "tesc", "tese", "geom"):
            stage_files[ext].append(rel)
            entry_files.append(rel)

        raw = path.read_text(encoding="utf-8", errors="replace")
        src = strip_comments(raw)

        incs = INCLUDE_RE.findall(src)
        include_graph[rel] = incs
        for inc in incs:
            if not (SHADERS_DIR / inc).is_file():
                includes_missing.append({"from": rel, "missing": inc})

        for m in MACRO_RE.findall(src):
            macros[m] += 1
        for m1, m2 in DEFINED_RE.findall(src):
            macros[m1 or m2] += 1

        for v in VERSION_RE.findall(src):
            versions[v.strip()] += 1
        for e in EXT_RE.findall(src):
            extensions[e.strip()] += 1

        file_loose = 0
        for utype, uname in UNIFORM_DECL_RE.findall(src):
            if "sampler" in utype:
                samplers[utype] += 1
            elif "image" in utype:
                pass
            else:
                file_loose += 1
                loose_uniform_total += 1
        if file_loose > 0:
            loose_uniform_files += 1

        for layout_str, quals, img_type, img_name in IMAGE_LAYOUT_RE.findall(src):
            fmt_match = re.search(r'\b(rgba32f|rgba16f|rgba8|rgba8ui|rgba8i|rg32f|rg16f|rg8|rg8ui|rg8i|r32f|r16f|r32ui|r32i|r16ui|r16i|r8)\b', layout_str)
            fmt = fmt_match.group(1) if fmt_match else "(unspecified)"
            if "writeonly" in quals:
                acc = "writeonly"
            elif "readonly" in quals:
                acc = "readonly"
            else:
                acc = "read_write"
            image_formats[fmt] += 1
            image_access[acc] += 1
            images.append({"file": rel, "name": img_name, "type": img_type, "format": fmt, "access": acc})

        for name in SSBO_RE.findall(src):
            ssbos.append({"file": rel, "name": name})
        for name in UBO_RE.findall(src):
            ubos.append({"file": rel, "name": name})

        outs = MRT_OUT_RE.findall(src)
        if outs:
            locs = [int(o[0]) for o in outs]
            if max(locs) > mrt_max_location:
                mrt_max_location = max(locs)
            if len(outs) > 1 or max(locs) > 0:
                mrt_shaders.append({"file": rel, "outputs": [{"location": int(l), "type": t, "name": n} for l, t, n in outs]})

        for b in BUILTIN_RE.findall(src):
            builtins[b] += 1

    programs = extract_programs_from_binary()
    OUT_PROGS.write_text(json.dumps({"count": len(programs), "programs": programs}, indent=2) + "\n")

    audit = {
        "total_shader_files": len(files),
        "counts_by_ext": dict(sorted(stage_counts.items())),
        "counts_by_dir": dict(sorted(by_dir.items())),
        "entrypoints_by_stage": {k: sorted(v) for k, v in sorted(stage_files.items())},
        "missing_includes": includes_missing,
        "versions_in_source": dict(versions),
        "extensions_in_source": dict(extensions),
        "macros": dict(macros.most_common()),
        "samplers": dict(samplers.most_common()),
        "images_count": len(images),
        "image_formats": dict(image_formats.most_common()),
        "image_access": dict(image_access.most_common()),
        "images": images,
        "ssbos_count": len(ssbos),
        "ssbos": ssbos,
        "ubos_count": len(ubos),
        "ubos": ubos,
        "loose_uniform_files": loose_uniform_files,
        "loose_uniform_declarations": loose_uniform_total,
        "mrt_max_location": mrt_max_location,
        "mrt_shaders_count": len(mrt_shaders),
        "mrt_shaders": mrt_shaders,
        "builtins": dict(builtins.most_common()),
        "discovered_programs_in_rodata": len(programs),
    }
    OUT_JSON.write_text(json.dumps(audit, indent=2) + "\n")

    lines = [
        "# ff6hd GLSL Shader Audit (OpenGL 4.5 -> WebGPU/WGSL)",
        "",
        f"- **Total shader files**: {len(files)}",
        f"- **Counts by extension**: {dict(sorted(stage_counts.items()))}",
        f"- **Missing `#include` references**: {len(includes_missing)}",
        f"- **Programs recovered from `.rodata`**: {len(programs)}",
        f"- **Files with loose non-opaque `uniform`s**: {loose_uniform_files} ({loose_uniform_total} declarations)",
        f"- **Storage images (`image*`)**: {len(images)} — formats: {dict(image_formats.most_common())}, access: {dict(image_access.most_common())}",
        f"- **SSBOs (`buffer`)**: {len(ssbos)}",
        f"- **UBOs (`uniform { ... }`)**: {len(ubos)}",
        f"- **MRT fragment shaders (>1 output or loc>0)**: {len(mrt_shaders)} (max location = {mrt_max_location})",
        "",
        "## Counts by Subsystem Directory",
        "| Directory | Files |",
        "|---|---:|",
    ]
    for d, c in sorted(by_dir.items()):
        lines.append(f"| `{d}` | {c} |")

    lines += [
        "",
        "## Samplers",
        "| Type | Count |",
        "|---|---:|",
    ]
    for k, v in samplers.most_common():
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "## Storage Images (`image*`)",
        "| File | Name | Type | Format | Access |",
        "|---|---|---|---|---|",
    ]
    for img in images:
        lines.append(f"| `{img['file']}` | `{img['name']}` | `{img['type']}` | `{img['format']}` | `{img['access']}` |")

    lines += [
        "",
        "## Key GLSL Builtins & Intrinsics",
        "| Builtin / Intrinsic | Count |",
        "|---|---:|",
    ]
    for k, v in builtins.most_common():
        lines.append(f"| `{k}` | {v} |")

    lines += [
        "",
        "## Preprocessor Macros (`#ifdef` / `#ifndef` / `defined()`)",
        "| Macro | Occurrences |",
        "|---|---:|",
    ]
    for k, v in macros.most_common():
        lines.append(f"| `{k}` | {v} |")

    if includes_missing:
        lines += ["", "## Missing Includes"]
        for mi in includes_missing:
            lines.append(f"- `{mi['from']}` -> `{mi['missing']}`")

    if ssbos:
        lines += ["", "## SSBOs"]
        for s in ssbos:
            lines.append(f"- `{s['file']}`: `{s['name']}`")

    if ubos:
        lines += ["", "## UBOs"]
        for u in ubos:
            lines.append(f"- `{u['file']}`: `{u['name']}`")

    lines += ["", "## Compute / Tessellation Stages"]
    for st in ("comp", "tesc", "tese", "geom"):
        if stage_files.get(st):
            lines.append(f"### `.{st}` ({len(stage_files[st])})")
            for f in sorted(stage_files[st]):
                lines.append(f"- `{f}`")

    OUT_MD.write_text("\n".join(lines) + "\n")
    print(f"Audit complete: {len(files)} shaders, {len(programs)} programs, {len(images)} images, {len(ssbos)} SSBOs, {len(includes_missing)} missing includes")


if __name__ == "__main__":
    main()

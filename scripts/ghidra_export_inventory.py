#!/usr/bin/env python3
"""Label all epoxy_gl*/SDL_*/FT_* symbols in the Ghidra project, decompile focused entrypoints,
and emit ghidra_inventory.json, gl_api_map.md, and decompiled_entrypoints.c.
"""
import json
from collections import defaultdict
from pathlib import Path

from elftools.elf.elffile import ELFFile

ROOT = Path("/home/antigravity/ff6hd-wasm")
BIN_PATH = ROOT / "work" / "bin" / "ff6hd"
PROJ_DIR = ROOT / "ghidra_proj"
PROJ_NAME = "ff6hd"
GL_XREFS_PATH = ROOT / "analysis" / "gl_xrefs_fast.json"
ALL_XREFS_PATH = ROOT / "analysis" / "all_xrefs_fast.json"
OUT_JSON = ROOT / "analysis" / "ghidra_inventory.json"
OUT_MD = ROOT / "analysis" / "gl_api_map.md"
OUT_C = ROOT / "analysis" / "decompiled_entrypoints.c"


def load_elf_symbols():
    """Return (epoxy_gl_ptrs: dict[va, name], plt_stubs: dict[va, name])."""
    import struct
    unpack_i32 = struct.Struct("<i").unpack_from
    with open(BIN_PATH, "rb") as f:
        ef = ELFFile(f)
        dynsym = ef.get_section_by_name(".dynsym")
        rela_dyn = ef.get_section_by_name(".rela.dyn")
        rela_plt = ef.get_section_by_name(".rela.plt")
        plt = ef.get_section_by_name(".plt")

        epoxy_ptrs = {}
        for rel in rela_dyn.iter_relocations():
            si = rel["r_info_sym"]
            if si == 0:
                continue
            nm = dynsym.get_symbol(si).name
            if nm.startswith("epoxy_gl"):
                epoxy_ptrs[rel["r_offset"]] = nm

        got_to_plt = {}
        for rel in rela_plt.iter_relocations():
            si = rel["r_info_sym"]
            if si == 0:
                continue
            nm = dynsym.get_symbol(si).name
            if nm.startswith(("SDL_", "FT_", "epoxy_")):
                got_to_plt[rel["r_offset"]] = nm

        plt_va = plt["sh_addr"]
        plt_data = plt.data()
        plt_stubs = {}
        pos = plt_data.find(b"\xff\x25")
        while pos != -1:
            if pos + 6 <= len(plt_data):
                disp = unpack_i32(plt_data, pos + 2)[0]
                tgt = plt_va + pos + 6 + disp
                if tgt in got_to_plt:
                    start = pos - 4 if (pos >= 4 and plt_data[pos - 4 : pos] == b"\xf3\x0f\x1e\xfa") else pos
                    plt_stubs[plt_va + start] = got_to_plt[tgt]
            pos = plt_data.find(b"\xff\x25", pos + 1)

    return epoxy_ptrs, plt_stubs


def categorize_gl(name: str) -> str:
    n = name.replace("epoxy_gl", "")
    if any(k in n for k in ("Shader", "Program", "Uniform", "ValidateProgram")):
        return "Shaders / Programs / Uniforms"
    if any(k in n for k in ("Texture", "TexParameter", "TexImage", "TexSubImage", "ActiveTexture", "BindImageTexture", "CopyImageSubData", "GenerateTextureMipmap", "PixelStore")):
        return "Textures / Storage Images"
    if any(k in n for k in ("Framebuffer", "DrawBuffer", "ReadBuffer", "ClearBuffer", "ClearColor", "ClearDepth", "Clear")):
        return "Framebuffers / Clears"
    if any(k in n for k in ("Buffer", "VertexArray")):
        return "Buffers / VAOs"
    if any(k in n for k in ("Draw", "MultiDraw", "PatchParameter", "DispatchCompute")):
        return "Draw / Compute / Tessellation"
    if any(k in n for k in ("Blend", "ColorMask", "Depth", "Cull", "FrontFace", "Polygon", "Scissor", "Viewport", "Enable", "Disable", "IsEnabled")):
        return "Pipeline / Render State"
    if any(k in n for k in ("Barrier", "Sync", "Fence", "Finish", "Flush", "Query")):
        return "Sync / Barriers / Queries"
    if any(k in n for k in ("ReadPixels", "GetTexture", "GetNamedBuffer")):
        return "Readbacks"
    return "Queries / Misc / Diagnostics"


def main() -> None:
    import pyghidra

    pyghidra.start()

    from ghidra.app.cmd.disassemble import DisassembleCommand
    from ghidra.app.cmd.function import CreateFunctionCmd
    from ghidra.app.decompiler import DecompInterface
    from ghidra.program.model.data import PointerDataType
    from ghidra.program.model.symbol import SourceType
    from ghidra.util.task import ConsoleTaskMonitor

    gl_xrefs = json.loads(GL_XREFS_PATH.read_text())
    all_xrefs = json.loads(ALL_XREFS_PATH.read_text())
    epoxy_ptrs, plt_stubs = load_elf_symbols()

    # Build targeted function list (label, elf_va_int)
    targets = [
        ("main", int(all_xrefs["main_va"], 16)),
        ("shader_cache_program_binary_caller", 0x246bd0),
        ("patch_parameteri_caller", 0x234190),
        ("terrain_tesc_string_caller", 0x13069b0),
        ("subprocess_and_shader_cache_caller", 0x241bf0),
        ("lakesnes_rom_loader", 0x2dc910),
        ("sdl_audio_init", 0x21a540),
        ("gl_read_pixels_wrapper", 0x114be30),
        ("gl_map_named_buffer_wrapper", 0xcc9690),
        ("gl_texture_barrier_caller", 0x10b62e0),
        ("gl_high_fanout_wrapper_24calls", 0x106cba0),
        ("gl_multidraw_elements_indirect_caller", 0x10892c0),
    ]

    monitor = ConsoleTaskMonitor()
    with pyghidra.open_project(str(PROJ_DIR), PROJ_NAME, create=False) as project:
        df = project.getProjectData().getRootFolder().getFile("ff6hd")
        if df is None:
            raise RuntimeError("Could not find 'ff6hd' inside Ghidra project")
        from java.lang import Object as JObject
        consumer = JObject()
        program = df.getDomainObject(consumer, True, False, monitor)
        try:
            af = program.getAddressFactory()
            symtab = program.getSymbolTable()
            fm = program.getFunctionManager()
            listing = program.getListing()
            base_off = program.getImageBase().getOffset()
            print(f"Ghidra image base: 0x{base_off:x} | labeling {len(epoxy_ptrs)} epoxy_gl* + {len(plt_stubs)} PLT stubs...")

            def to_ghidra_addr(elf_va: int):
                return af.getDefaultAddressSpace().getAddress(base_off + elf_va)

            # Check if Ghidra already uses elf_va directly (base_off == 0) or image base (0x100000)
            main_elf = int(all_xrefs["main_va"], 16)
            if fm.getFunctionAt(af.getDefaultAddressSpace().getAddress(main_elf)) is not None:
                base_off = 0
                print("Detected ELF VA == Ghidra VA (base_off=0)")
            elif fm.getFunctionAt(to_ghidra_addr(main_elf)) is not None:
                print(f"Detected PIE base offset: 0x{base_off:x}")
            else:
                # Inspect program's .text memory block start to confirm offset
                blk = program.getMemory().getBlock(".text")
                print(f".text block start in Ghidra: {blk.getStart() if blk else None}, using base_off=0x{base_off:x}")

            tx = program.startTransaction("Seed GL/SDL symbols and target functions")
            ok_tx = False
            try:
                ptr_dt = PointerDataType()
                for va, nm in epoxy_ptrs.items():
                    addr = to_ghidra_addr(va)
                    symtab.createLabel(addr, nm, SourceType.USER_DEFINED)
                    try:
                        listing.clearCodeUnits(addr, addr.add(7), False)
                        listing.createData(addr, ptr_dt)
                    except Exception:
                        pass

                for va, nm in plt_stubs.items():
                    addr = to_ghidra_addr(va)
                    symtab.createLabel(addr, nm, SourceType.USER_DEFINED)

                # Disassemble & create target functions
                created_funcs = []
                for label, elf_va in targets:
                    addr = to_ghidra_addr(elf_va)
                    fn = fm.getFunctionAt(addr)
                    if fn is None:
                        DisassembleCommand(addr, None, True).applyTo(program, monitor)
                        CreateFunctionCmd(addr).applyTo(program, monitor)
                        fn = fm.getFunctionAt(addr)
                    if fn is not None and label == "main" and fn.getName().startswith("FUN_"):
                        fn.setName("main", SourceType.USER_DEFINED)
                    created_funcs.append((label, elf_va, fn))

                ok_tx = True
            finally:
                program.endTransaction(tx, ok_tx)

            df.save(monitor)
            print("Saved labeled Ghidra project ff6hd.")

            # Decompile targets with 30s timeout each
            decomp = DecompInterface()
            decomp.openProgram(program)
            c_chunks = [
                "/* Targeted Ghidra decompilation of key ff6hd entrypoints & GL/SDL wrappers */\n",
                f"/* Binary: ff6hd (Linux ELF x86-64, GCC 15.2.0) | Ghidra image base: 0x{base_off:x} */\n\n",
            ]
            decomp_summary = []
            for label, elf_va, fn in created_funcs:
                if fn is None:
                    decomp_summary.append({"label": label, "elf_va": f"0x{elf_va:x}", "status": "no_function", "size": 0})
                    c_chunks.append(f"/* ===== {label} @ ELF 0x{elf_va:x}: NO FUNCTION CREATED ===== */\n\n")
                    continue
                sz = int(fn.getBody().getNumAddresses())
                res = decomp.decompileFunction(fn, 30, monitor)
                status = "ok" if res.decompileCompleted() else f"failed: {res.getErrorMessage()}"
                decomp_summary.append({
                    "label": label,
                    "elf_va": f"0x{elf_va:x}",
                    "ghidra_addr": str(fn.getEntryPoint()),
                    "size": sz,
                    "status": status,
                })
                c_chunks.append(f"/* ===== {label}: {fn.getName()} @ ELF 0x{elf_va:x} (Ghidra {fn.getEntryPoint()}, size={sz}) ===== */\n")
                if res.decompileCompleted():
                    c_chunks.append(res.getDecompiledFunction().getC())
                else:
                    c_chunks.append(f"/* DECOMPILATION INCOMPLETE: {res.getErrorMessage()} */\n")
                c_chunks.append("\n\n")
                print(f"  decomp {label:38s} (0x{elf_va:x}, {sz:5d}B): {status}")
            decomp.dispose()

            OUT_C.write_text("".join(c_chunks))
        finally:
            program.release(consumer)

    # Group all 160 epoxy_gl* symbols by category
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for sym, callers in gl_xrefs["gl_to_callers"].items():
        by_cat[categorize_gl(sym)].append({
            "symbol": sym,
            "caller_funcs": len(callers),
            "total_refs": sum(c["ref_count"] for c in callers),
            "top_callers": [c["func_addr"] for c in callers[:4]],
        })

    # Write ghidra_inventory.json
    inventory = {
        "binary": "ff6hd (Linux x86-64 ELF, GCC 15.2.0, stripped)",
        "image_base_offset": f"0x{base_off:x}",
        "main_elf_va": all_xrefs["main_va"],
        "total_fde_functions": all_xrefs["total_fde_functions"],
        "gl_symbols_total": gl_xrefs["total_epoxy_gl_symbols"],
        "gl_symbols_mapped": gl_xrefs["symbols_with_xrefs"],
        "gl_unique_caller_functions": gl_xrefs["unique_caller_functions"],
        "sdl_symbols_mapped": all_xrefs["sdl_syms_count"],
        "ft_symbols_mapped": all_xrefs["ft_syms_count"],
        "embedded_emulator_core": "LakeSnes (MIT-licensed C SNES core)",
        "gl_by_category": {k: sorted(v, key=lambda x: -x["total_refs"]) for k, v in sorted(by_cat.items())},
        "top_20_largest_functions": all_xrefs["top_20_largest_functions"],
        "top_20_gl_wrappers": gl_xrefs["top_30_gl_caller_functions"][:20],
        "key_string_callers": all_xrefs["key_string_callers"],
        "decompiled_entrypoints": decomp_summary,
    }
    OUT_JSON.write_text(json.dumps(inventory, indent=2) + "\n")

    # Write gl_api_map.md
    md = [
        "# ff6hd OpenGL 4.5 / SDL3 / FreeType API Map",
        "",
        f"- **Binary**: `ff6hd` (Linux x86-64 ELF, GCC 15.2.0, stripped)",
        f"- **Functions (`.eh_frame` FDEs)**: {all_xrefs['total_fde_functions']:,}",
        f"- **`main`**: `{all_xrefs['main_va']}`",
        f"- **Embedded SNES core**: **LakeSnes** (`\"LakeSnes rejected ROM\"` @ `0x2dc910`, `0x32abd0`)",
        f"- **OpenGL (`epoxy_gl*`)**: {gl_xrefs['symbols_with_xrefs']}/{gl_xrefs['total_epoxy_gl_symbols']} symbols mapped across **{gl_xrefs['unique_caller_functions']}** functions",
        f"- **SDL3**: {all_xrefs['sdl_syms_count']} imported symbols | **FreeType**: {all_xrefs['ft_syms_count']} imported symbols",
        "",
        "## Critical Non-Web / OS-Specific SDL3 Callers",
        "| SDL3 Symbol | Functions | Sample Caller(s) | Browser Replacement |",
        "|---|---:|---|---|",
    ]
    sdl_notes = [
        ("SDL_CreateProcessWithProperties", "Web Worker or in-process background task"),
        ("SDL_KillProcess", "Terminate Worker / cancel token"),
        ("SDL_WaitProcess", "Async Worker Promise"),
        ("SDL_ShowOpenFileDialog", "HTML `<input type=file>`"),
        ("SDL_ShowOpenFolderDialog", "File System Access API / zip upload"),
        ("SDL_ShowSaveFileDialog", "Blob download link"),
        ("SDL_OpenAudioDeviceStream", "Emscripten SDL3 AudioWorklet / Web Audio"),
        ("SDL_GL_CreateContext", "Replace with `wgpu::Instance` / surface"),
        ("SDL_GL_SwapWindow", "Replace with `surface.Present()` (requestAnimationFrame)"),
        ("SDL_GetUserFolder", "IndexedDB (`IDBFS`) mount"),
    ]
    for sym, note in sdl_notes:
        cs = all_xrefs["sdl_callers"].get(sym, [])
        sample = ", ".join(f"`{c['func_addr']}`" for c in cs[:3])
        md.append(f"| `{sym}` | {len(cs)} | {sample} | {note} |")

    md += ["", "## OpenGL 4.5 Calls by Category (160 Symbols)"]
    for cat, items in sorted(by_cat.items()):
        md.append(f"\n### {cat} ({len(items)} symbols)")
        md.append("| Symbol | Funcs | Refs | Top Caller(s) |")
        md.append("|---|---:|---:|---|")
        for it in sorted(items, key=lambda x: -x["total_refs"]):
            tc = ", ".join(f"`{a}`" for a in it["top_callers"] if a)
            md.append(f"| `{it['symbol']}` | {it['caller_funcs']} | {it['total_refs']} | {tc} |")

    md += [
        "",
        "## Targeted Decompilation Results (`analysis/decompiled_entrypoints.c`)",
        "| Label | ELF VA | Size (B) | Status |",
        "|---|---|---:|---|",
    ]
    for ds in decomp_summary:
        md.append(f"| `{ds['label']}` | `{ds['elf_va']}` | {ds['size']:,} | {ds['status']} |")

    OUT_MD.write_text("\n".join(md) + "\n")
    print(f"Wrote {OUT_JSON}, {OUT_MD}, {OUT_C}")


if __name__ == "__main__":
    main()

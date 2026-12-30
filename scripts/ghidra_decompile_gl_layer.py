#!/usr/bin/env python3
"""Decompile the core gl:: layer (0x112d000..0x1159000) and key GL helpers from ff6hd.gpr."""
from pathlib import Path

ROOT = Path("/home/antigravity/ff6hd-wasm")
PROJ_DIR = ROOT / "ghidra_proj"
PROJ_NAME = "ff6hd"
OUT_C = ROOT / "analysis" / "decompiled_gl_layer.c"

TARGETS = [
    # gl::Shader / gl::CompileJob
    ("gl_shader_compile_link", 0x112da40),
    ("gl_shader_finalize_cache", 0x11307e0),
    ("gl_shader_build_full", 0x1155f10),
    ("gl_uniform_mat3", 0x1157990),
    ("gl_uniform_mat4", 0x1157c70),
    # gl::Framebuffer & blit / bind / viewport / fullscreen
    ("gl_framebuffer_create", 0x114b1d0),
    ("gl_framebuffer_destroy", 0x114b0c0),
    ("gl_framebuffer_bind_viewport", 0x114b090),
    ("gl_framebuffer_blit_named_1", 0x114ad70),
    ("gl_framebuffer_blit_named_2", 0x114ae80),
    ("gl_framebuffer_blit_named_3", 0x114aef0),
    ("gl_framebuffer_blit_or_copy", 0x114af60),
    ("gl_framebuffer_blit_named_4", 0x114b040),
    ("gl_draw_fullscreen_tri", 0x114bd90),
    # gl::Texture & clear / storage / upload
    ("gl_tex_clear_1", 0x1139840),
    ("gl_tex_clear_2", 0x113b4c0),
    ("gl_tex_create_2d_a", 0x113b5a0),
    ("gl_tex_storage_2d", 0x114ab40),
    ("gl_tex_storage_3d", 0x114ab80),
    ("gl_tex_create_2d_b", 0x114abc0),
    ("gl_tex_subimage_2d_a", 0x114acc0),
    ("gl_tex_subimage_2d_b", 0x114ad00),
    # gl::Fence / sync / readback / error
    ("gl_fence_sync_wait", 0x114a760),
    ("gl_read_pixels", 0x114be30),
    ("gl_get_error", 0x114bff0),
    # Key non-gl:: helpers
    ("helper_mipmap_gen", 0xccad80),
    ("helper_get_tex_subimage_sync", 0xd14910),
    ("helper_compute_bind_image_sync", 0x12eba00),
]


def main() -> None:
    import pyghidra

    pyghidra.start()

    from ghidra.app.cmd.disassemble import DisassembleCommand
    from ghidra.app.cmd.function import CreateFunctionCmd
    from ghidra.app.decompiler import DecompInterface
    from ghidra.util.task import ConsoleTaskMonitor
    from java.lang import Object as JObject

    monitor = ConsoleTaskMonitor()
    with pyghidra.open_project(str(PROJ_DIR), PROJ_NAME, create=False) as project:
        root_folder = project.getProjectData().getRootFolder()
        df = root_folder.getFile("ff6hd") or root_folder.getFile("ff6hd.0")
        if df is None:
            files = list(root_folder.getFiles())
            if not files:
                raise RuntimeError("Could not find any program inside Ghidra project")
            df = files[0]
        print(f"Opened Ghidra program file: {df.getName()}")
        consumer = JObject()
        program = df.getDomainObject(consumer, True, False, monitor)
        try:
            af = program.getAddressFactory()
            fm = program.getFunctionManager()
            base_off = program.getImageBase().getOffset()

            def to_addr(elf_va: int):
                return af.getDefaultAddressSpace().getAddress(base_off + elf_va)

            tx = program.startTransaction("Create gl:: layer functions")
            ok_tx = False
            created = []
            try:
                for label, elf_va in TARGETS:
                    addr = to_addr(elf_va)
                    fn = fm.getFunctionAt(addr)
                    if fn is None:
                        DisassembleCommand(addr, None, True).applyTo(program, monitor)
                        CreateFunctionCmd(addr).applyTo(program, monitor)
                        fn = fm.getFunctionAt(addr)
                    created.append((label, elf_va, fn))
                ok_tx = True
            finally:
                program.endTransaction(tx, ok_tx)

            program.save("Decompiled gl:: layer", monitor)

            decomp = DecompInterface()
            decomp.openProgram(program)
            chunks = [
                "/* Decompiled gl:: layer & key helpers from ff6hd (Linux x86-64 ELF) */\n",
                f"/* Ghidra image base: 0x{base_off:x} | Targets: {len(TARGETS)} */\n\n",
            ]
            ok_count = 0
            for label, elf_va, fn in created:
                if fn is None:
                    chunks.append(f"/* ===== {label} @ ELF 0x{elf_va:x}: NO FUNCTION ===== */\n\n")
                    print(f"  MISS {label:32s} @ 0x{elf_va:x}")
                    continue
                sz = int(fn.getBody().getNumAddresses())
                res = decomp.decompileFunction(fn, 30, monitor)
                if res.decompileCompleted():
                    ok_count += 1
                    chunks.append(f"/* ===== {label}: {fn.getName()} @ ELF 0x{elf_va:x} (size={sz}) ===== */\n")
                    chunks.append(res.getDecompiledFunction().getC())
                    chunks.append("\n\n")
                    print(f"  OK   {label:32s} @ 0x{elf_va:x} ({sz:5d}B)")
                else:
                    chunks.append(f"/* ===== {label} @ ELF 0x{elf_va:x} (size={sz}): FAILED {res.getErrorMessage()} ===== */\n\n")
                    print(f"  FAIL {label:32s} @ 0x{elf_va:x} ({sz:5d}B): {res.getErrorMessage()}")
            decomp.dispose()

            OUT_C.write_text("".join(chunks))
            print(f"Wrote {OUT_C} ({ok_count}/{len(TARGETS)} ok, {OUT_C.stat().st_size:,} bytes)")
        finally:
            program.release(consumer)


if __name__ == "__main__":
    main()
